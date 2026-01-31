import os
import torch
from torch import nn
import torch.nn.functional as F
import math
from transformers import AutoTokenizer
from datasets import load_from_disk
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import numpy as np

# --- MODEL ARCHITECTURE ---

class InputEmbeddings(nn.Module):
    def __init__(self, vocab_size=28996, d_model=512, max_len=2048):
        super().__init__()
        self.d_model = d_model
        self.word_embeddings = nn.Embedding(vocab_size, d_model)
        self.position_embeddings = nn.Embedding(num_embeddings=max_len, embedding_dim=d_model)
        self.LayerNorm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids):
        seq_length = input_ids.shape[1]
        word_embeds = self.word_embeddings(input_ids)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        pos_embed = self.position_embeddings(position_ids)
        embeddings = word_embeds + pos_embed
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class Attention(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.d_model = d_model
        self.WQ = nn.Linear(in_features=d_model, out_features=d_model)
        self.WK = nn.Linear(in_features=d_model, out_features=d_model)
        self.WV = nn.Linear(in_features=d_model, out_features=d_model)
    
    def forward(self, embeddings, context=None, mask=None):
        Q = self.WQ(embeddings)
        if context is None:
            K = self.WK(embeddings)
            V = self.WV(embeddings)
        else:
            K = self.WK(context)
            V = self.WV(context)

        weights = Q @ K.transpose(-2, -1) / math.sqrt(self.d_model)
        
        if mask is not None:
            weights = weights.masked_fill(mask == 0, -1e9)

        weights = F.softmax(weights, dim=-1)
        return weights @ V, weights

class MLP(nn.Module):
    def __init__(self, d_model=512, expansion_factor=4):
        super().__init__()
        self.layer1 = nn.Linear(d_model, d_model * expansion_factor)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(d_model * expansion_factor, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.gelu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        return x

class EncoderBlock(nn.Module):
    def __init__(self, d_model, expansion_factor, dropout=0.1):
        super().__init__()
        self.attention = Attention(d_model=d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.mlp = MLP(d_model=d_model, expansion_factor=expansion_factor)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        attention_out, _ = self.attention(x)
        x = self.norm1(x + self.dropout1(attention_out))
        mlp_out = self.mlp(x)
        x = self.norm2(x + self.dropout2(mlp_out))
        return x

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, expansion_factor, num_layers=6):
        super().__init__()
        self.embedding = InputEmbeddings(vocab_size=vocab_size, d_model=d_model)
        self.layers = nn.ModuleList([EncoderBlock(d_model, expansion_factor) for _ in range(num_layers)])

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        return x

class DecoderBlock(nn.Module):
    def __init__(self, d_model, expansion_factor, dropout=0.1):
        super().__init__()
        self.self_attention = Attention(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.cross_attention = Attention(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.mlp = MLP(d_model, expansion_factor)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(dropout)
        
    def forward(self, x, tgt_mask=None, encoder_output=None, src_mask=None):
        attn_out, _ = self.self_attention(x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(attn_out))
        
        if encoder_output is not None:
            attn_out, _ = self.cross_attention(x, context=encoder_output, mask=src_mask)
            x = self.norm2(x + self.dropout2(attn_out))
        
        mlp_out = self.mlp(x)
        x = self.norm3(x + self.dropout3(mlp_out))
        return x

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, expansion_factor, num_layers=6):
        super().__init__()
        self.embedding = InputEmbeddings(vocab_size=vocab_size, d_model=d_model)
        self.layers = nn.ModuleList([DecoderBlock(d_model, expansion_factor) for _ in range(num_layers)])

    def forward(self, x, tgt_mask=None, encoder_output=None, src_mask=None):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, tgt_mask, encoder_output, src_mask)
        return x

def create_masks(src, tgt, pad_token=0):
    src_mask = None
    if src is not None:
        src_mask = (src != pad_token).unsqueeze(1).unsqueeze(2)

    tgt_pad_mask = (tgt != pad_token).unsqueeze(1).unsqueeze(2)
    seq_len = tgt.size(1)
    nopeak_mask = torch.tril(torch.ones((1, 1, seq_len, seq_len), device=tgt.device)).bool()
    
    tgt_mask = tgt_pad_mask & nopeak_mask
    return src_mask, tgt_mask

class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, expansion_factor, num_layers=6):
        super().__init__()
        self.embedding = InputEmbeddings(vocab_size=vocab_size, d_model=d_model)
        self.encoder = Encoder(vocab_size=vocab_size, d_model=d_model, expansion_factor=expansion_factor, num_layers=num_layers)
        self.decoder = Decoder(vocab_size=vocab_size, d_model=d_model, expansion_factor=expansion_factor, num_layers=num_layers)
        self.projection = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, src=None, src_mask=None, tgt_mask=None):
        if tgt_mask is None:
            s_mask, t_mask = create_masks(src, tgt)
            tgt_mask = t_mask
            if src_mask is None:
                src_mask = s_mask

        if src is not None:
            encoder_output = self.encoder(src)
        else:
            encoder_output = None
        decoder_output = self.decoder(tgt, tgt_mask, encoder_output, src_mask)

        logits = self.projection(decoder_output)
        return logits

# --- DATASET ---

class TransformerDataset(Dataset):
    def __init__(self, tokens):
        self.tokens = tokens
        
    def __len__(self):
        return len(self.tokens)
        
    def __getitem__(self, idx):
        return torch.tensor(self.tokens[idx], dtype=torch.long)

# --- MAIN TRAINING SCRIPT ---

def main():
    DATA_PATH = "."
    TOKENIZER_PATH = "tokenizer"
    MODEL_SAVE_PATH = "trained_transformer.pth"
    BATCH_SIZE = 4
    EPOCHS = 12
    D_MODEL = 128
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement sur : {device}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    #dataset = load_from_disk(DATA_PATH)
    #dataset = dataset["train"].to_pandas()
    
    #en = dataset.original_version
    #fr = dataset.french_version
    #train_df = pd.concat([en, fr], axis=0).dropna()

    #Tokenization
    print("Tokenization ongoing")
    #tokens = [tokenizer(lyrics, padding='max_length', truncation=True).input_ids for lyrics in train_df]
    tokens = np.load('tokens.npy')

    dataset = TransformerDataset(tokens)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # model instantiate
    vocab_size = tokenizer.vocab_size
    model = Transformer(vocab_size=vocab_size, d_model=D_MODEL, expansion_factor=2, num_layers=8).to(device)
    
    # if torch.cuda.device_count() > 1:
    #     print(f"{torch.cuda.device_count()} GPUs used")
        # model = nn.DataParallel(model)

    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    print("Training...")
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_idx, batch in enumerate(dataloader):
            batch = batch.to(device)
            
            tgt_input = batch[:, :-1]
            tgt_output = batch[:, 1:]
            
            optimizer.zero_grad()
            logits = model(tgt_input)
            loss = criterion(logits.reshape(-1, vocab_size), tgt_output.reshape(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx} | Loss: {loss.item():.4f}")
                
        avg_loss = total_loss / len(dataloader)
        print(f"--- Epoch {epoch+1} done. Loss: {avg_loss:.4f} ---")
        
    if isinstance(model, nn.DataParallel):
        torch.save(model.module.state_dict(), MODEL_SAVE_PATH)
    else:
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved at : {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()
