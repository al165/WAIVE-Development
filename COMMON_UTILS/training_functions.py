from time import time

import numpy as np

import torch

def step(model, data, optimiser, criterion, device, training=True):
    Q = data.to(device)
    if training:
        optimiser.zero_grad()
        
    R, _ = model(Q) 
    loss = criterion(R, Q)
    
    return loss

def fit(model, dataset, optimiser, criterion, device, print_every=200):
    model.train()
    losses = []
    
    for i, data in enumerate(dataset):
        loss = step(model, data, optimiser, criterion, device, True)
        losses.append(loss.item())
        loss.backward()
        optimiser.step()
        
        if i % print_every == 0 and i > 0:
            print('\t batch {:4d} | loss {:.4f}'.format(i, np.mean(losses[-50:])))
            
    return np.mean(losses[-50:])

def validate(model, dataset, optimiser, criterion, device):
    model.eval()
    losses = []
    
    with torch.no_grad():
        for i, data in enumerate(dataset):
            loss = step(model, data, optimiser, criterion, device, training=False)
            losses.append(loss.item())
            
    return np.mean(losses)

def train(
    model, 
    train_loader, 
    val_loader, 
    optimiser, 
    criterion,
    device='cpu',
    train_losses=[],
    val_losses=[],
    epochs=1, 
    print_every=1
):
    train_start = time()
    print(' == Started Training model ==')

    for epoch in range(epochs):
        start = time()

        train_ds_losses = []
        val_ds_losses = []
        
        train_loss = fit(model, train_loader, optimiser, criterion, device)
        val_loss = validate(model, val_loader, optimiser, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if epoch%print_every == 0:
            end_time = time() - start
            total_time = time() - train_start
            total_text = '{:02d}:{:02d}'.format(int(total_time//60), int(total_time%60))
            print('Epoch {:2} of {}:'.format(epoch+1, epochs))
            print('\t\t train: {:.4f} | validation: {:.4f} | epoch in {:3.2f}s | total time {}'.format(
                train_loss, val_loss, end_time, total_text))
            
    return train_losses, val_losses