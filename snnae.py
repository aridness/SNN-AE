import os
import sys
import itertools
import numpy as np
from sklearn.metrics import roc_curve, auc

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    from snntorch.export_nir import export_to_nir
except ImportError:
    pass

import snntorch as snn

from matplotlib import pyplot as plt
import colorsys
import matplotlib
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties

labelfont = FontProperties()
labelfont.set_family('serif')
labelfont.set_name('Times New Roman')
labelfont.set_size(22)

axislabelfont = FontProperties()
axislabelfont.set_family('serif')
axislabelfont.set_name('Times New Roman')
axislabelfont.set_size(22)

tickfont = FontProperties()
tickfont.set_family('serif')
tickfont.set_name('Times New Roman')
tickfont.set_size(22)

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.default"] = "rm"
plt.rcParams['text.usetex'] = False

# define Network
class SNNAE(nn.Module):
    
    def __init__( self, input_dim=None, beta=0.5, thresh=1.0, num_steps=5, layers=[128,64], latent_dim=5, hidden_dim=128, lr=0.001, quant=False, qpr=8 ):
        super().__init__()

        if input_dim is None:
            print("You need to define the `input_dim` parameter")
            sys.exit()
        
        # network params
        self.input_dim = input_dim
        self.beta = beta
        self.thresh = thresh
        self.num_steps = num_steps
        self.encoder_layer_dims = layers.copy()
        self.decoder_layer_dims = layers.copy()
        self.decoder_layer_dims.reverse()
        self.num_layers = len(layers)
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.quant = quant
        self.qpr = qpr
        self.dtype = torch.float
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        
        if not self.quant:    
            # init encoder layers
            self.encoder_layers = []
            self.encoder_layers.append( nn.Linear( self.input_dim, self.encoder_layer_dims[0] ) )
            self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
            if self.num_layers > 1:
                for i, _ in enumerate(self.encoder_layer_dims):
                    if i == self.num_layers-1:
                        self.encoder_layers.append( nn.Linear( self.encoder_layer_dims[i], self.latent_dim )  )
                        self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
                    else:
                        self.encoder_layers.append( nn.Linear( self.encoder_layer_dims[i], self.encoder_layer_dims[i+1] )  )
                        self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
            else:
                self.encoder_layers.append( nn.Linear( self.encoder_layer_dims[0], self.latent_dim )  )
                self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
    
            # init decoder layers
            self.decoder_layers = []
            self.decoder_layers.append( nn.Linear( self.latent_dim, self.decoder_layer_dims[0] ) )
            self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
            if self.num_layers > 1:
                for i, _ in enumerate(self.decoder_layer_dims):
                    if i == self.num_layers-1:
                        self.decoder_layers.append( nn.Linear( self.decoder_layer_dims[i], self.input_dim )  )
                        self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh*1000 ) )
                    else:
                        self.decoder_layers.append( nn.Linear( self.decoder_layer_dims[i], self.decoder_layer_dims[i+1] )  )
                        self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
            else:
                self.decoder_layers.append( nn.Linear( self.decoder_layer_dims[0], self.input_dim )  )
                self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh*1000 ) )
        else:
            import brevitas.nn as qnn # type: ignore
            from snntorch.functional import quant
            self.quant_input = qnn.QuantIdentity(bit_width=self.qpr, return_quant_tensor=True)
            q_lif = quant.state_quant(num_bits=self.qpr, uniform=True, threshold=self.thresh) # type: ignore
            # init encoder layers
            self.encoder_layers = []
            self.encoder_layers.append( qnn.QuantLinear(self.input_dim, self.encoder_layer_dims[0], bias=True, weight_bit_width=self.qpr) )
            self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh, state_quant=q_lif ) ) # type: ignore
            if self.num_layers > 1:
                for i, _ in enumerate(self.encoder_layer_dims):
                    if i == self.num_layers-1:
                        self.encoder_layers.append( qnn.QuantLinear(self.encoder_layer_dims[i],self.latent_dim, bias=True, weight_bit_width=self.qpr)  )
                        self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh, state_quant=q_lif ) ) # type: ignore
                    else:
                        self.encoder_layers.append( qnn.QuantLinear(self.encoder_layer_dims[i], self.encoder_layer_dims[i+1], bias=True, weight_bit_width=self.qpr)  )
                        self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh, state_quant=q_lif ) ) # type: ignore
            else:
                self.encoder_layers.append( qnn.QuantLinear(self.encoder_layer_dims[0], self.latent_dim, bias=True, weight_bit_width=self.qpr)  )
                self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh, state_quant=q_lif ) ) # type: ignore
    
            # init decoder layers
            self.decoder_layers = []
            self.decoder_layers.append( qnn.QuantLinear(self.latent_dim, self.decoder_layer_dims[0], bias=True, weight_bit_width=self.qpr) )
            self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh, state_quant=q_lif ) ) # type: ignore
            if self.num_layers > 1:
                for i, _ in enumerate(self.decoder_layer_dims):
                    if i == self.num_layers-1:
                        self.decoder_layers.append( qnn.QuantLinear(self.decoder_layer_dims[i], self.input_dim, bias=True, weight_bit_width=self.qpr)  )
                        self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh*1000, state_quant=q_lif ) ) # type: ignore
                    else:
                        self.decoder_layers.append( qnn.QuantLinear(self.decoder_layer_dims[i], self.decoder_layer_dims[i+1], bias=True, weight_bit_width=self.qpr)  )
                        self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh, state_quant=q_lif ) ) # type: ignore
            else:
                self.decoder_layers.append( qnn.QuantLinear(self.decoder_layer_dims[0], self.input_dim, bias=True, weight_bit_width=self.qpr)  )
                self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh*1000, state_quant=q_lif ) ) # type: ignore

        self.encoder_layers = nn.ModuleList( self.encoder_layers )
        self.decoder_layers = nn.ModuleList( self.decoder_layers )

        print(self.encoder_layers)
        print(self.decoder_layers)
        
        # send network to device
        self.to( self.device )

        # training
        self.loss = nn.MSELoss()
        self.loss_eval = nn.MSELoss( reduction='none' )
        self.lr = lr
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, betas=(0.9, 0.999))
        self.loss_hist = []
        self.spikes = []

    def forward(self, x):

        if self.quant:
            x = self.quant_input( x )
        
        if not self.training:
            self.spikes = []

        # init hidden states at t=0
        mem_encode = [ lif.init_leaky() for i,lif in enumerate(self.encoder_layers) if i%2==1 ] # type: ignore
        mem_decode = [ lif.init_leaky() for i,lif in enumerate(self.decoder_layers) if i%2==1 ] # type: ignore

        # record the final layers
        spk_encode_rec = []
        mem_encode_rec = []
        spk_decode_rec = []
        mem_decode_rec = []

        cur_encode_0 = self.encoder_layers[0]( x )
        for step in range(self.num_steps):
            spk_encode, mem_encode[0] = self.encoder_layers[1]( cur_encode_0, mem_encode[0] )
            if not self.training:
                self.spikes.append( spk_encode.detach() )
            if self.num_layers > 1:
                for i in range(self.num_layers+1):
                    if i==0:
                        continue
                    cur_encode = self.encoder_layers[2*i]( spk_encode )
                    spk_encode, mem_encode[i] = self.encoder_layers[2*i+1]( cur_encode, mem_encode[i] )
                    if not self.training:
                        self.spikes.append( spk_encode.detach() )
            else:
                cur_encode = self.encoder_layers[2]( spk_encode )
                spk_encode, mem_encode[1] = self.encoder_layers[3]( cur_encode, mem_encode[1] )
                if not self.training:
                    self.spikes.append( spk_encode.detach() )
            spk_encode_rec.append( spk_encode )
            mem_encode_rec.append( mem_encode[-1] )

        for step in range(self.num_steps):
            cur_decode = self.decoder_layers[0]( spk_encode_rec[step] )
            spk_decode, mem_decode[0] = self.decoder_layers[1]( cur_decode, mem_decode[0] )
            if not self.training:
                self.spikes.append( spk_decode.detach() )
            if self.num_layers > 1:
                for i in range(self.num_layers+1):
                    if i==0:
                        continue
                    cur_decode = self.decoder_layers[2*i]( spk_decode )
                    spk_decode, mem_decode[i] = self.decoder_layers[2*i+1]( cur_decode, mem_decode[i] )
                    if not self.training:
                        self.spikes.append( spk_decode.detach() )
            else:
                cur_decode = self.decoder_layers[2]( spk_decode )
                spk_decode, mem_decode[1] = self.decoder_layers[3]( cur_decode, mem_decode[1] )
                if not self.training:
                    self.spikes.append( spk_decode.detach() )
            spk_decode_rec.append( spk_decode )
            mem_decode_rec.append( mem_decode[-1] )

        return mem_decode_rec[-1]

    def encode(self, x):
        self.eval()
        x = x.to(self.device)
        if self.quant:
            x = self.quant_input( x )
        
        latent_spikes = []

        # init hidden states at t=0
        mem_encode = [ lif.init_leaky() for i,lif in enumerate(self.encoder_layers) if i%2==1 ] # type: ignore

        for step in range(self.num_steps):
            cur_encode = self.encoder_layers[0]( x )
            spk_encode, mem_encode[0] = self.encoder_layers[1]( cur_encode, mem_encode[0] )
            if self.num_layers > 1:
                for i in range(self.num_layers+1):
                    if i==0:
                        continue
                    cur_encode = self.encoder_layers[2*i]( spk_encode )
                    spk_encode, mem_encode[i] = self.encoder_layers[2*i+1]( cur_encode, mem_encode[i] )
            else:
                cur_encode = self.encoder_layers[2]( spk_encode )
                spk_encode, mem_encode[1] = self.encoder_layers[3]( cur_encode, mem_encode[1] )
            latent_spikes.append( spk_encode )
        self.train()
        return torch.stack(latent_spikes, dim=1)  # (batch, num_steps, latent_dim)

    def train_model(self, dataloader, num_epochs=10):
        # loop epochs
        for epoch in range(num_epochs):
            train_batch = iter(dataloader)
            epoch_loss = 0
            n_events_in_epoch = 0
            for data, _ in train_batch:
                data = data.to(self.device)
                self.train()
                mem_rec = self( data )
                loss_val = self.loss( mem_rec, data )
                self.optimizer.zero_grad()
                loss_val.backward()
                self.optimizer.step()        
                epoch_loss += loss_val.detach().item()
                n_events_in_epoch += 1
            epoch_loss = epoch_loss / n_events_in_epoch
            self.loss_hist.append( epoch_loss )
            print( "epoch " + str(epoch) + " - " + "loss: " + str( epoch_loss ) )
        

    def eval_model(self, test_dataloader):
        self.eval()
        eval_losses = []
        eval_labels = []
        eval_batch = iter(test_dataloader)
        with torch.no_grad():
            for data, labels in eval_batch:
                data = data.to(self.device)
                mem_rec = self.forward( data )
                loss_vals = self.loss_eval( mem_rec, data )
                eval_losses.append( loss_vals.detach().cpu().numpy().sum(axis=-1) )
                eval_labels.append( labels.detach().cpu().numpy() )
        eval_losses = np.concatenate( eval_losses, axis=-1 ).reshape(-1)
        eval_labels = np.concatenate( eval_labels, axis=-1 ).reshape(-1)
        fpr, tpr, thresholds = roc_curve( eval_labels, eval_losses )
        roc_auc = auc(fpr, tpr)
        inv_fpr = 1 / fpr
        target_tpr = 0.3
        index = np.argmin(np.abs(tpr - target_tpr))
        inv_fpr_at_0_3 = inv_fpr[index]
        return tpr, inv_fpr, roc_auc, inv_fpr_at_0_3

    def eval_sparsity(self, test_dataloader):
        self.eval()
        eval_batch = iter(test_dataloader)
        eval_spikes = []
        with torch.no_grad():
            for data, labels in eval_batch:
                data = data.to(self.device)
                mem_rec = self.forward( data )
                batch_mean = torch.cat([xs.detach().flatten() for xs in self.spikes]).mean().item()
                eval_spikes.append( batch_mean )
        return float(np.mean(eval_spikes))

    def plot_roc_curve(self, test_dataloader, labels=None, savefig=None, show_plots=True):
        eval_losses, eval_labels, roc_auc, inv_fpr_at_0_3 = self.eval_model(test_dataloader)
        fpr, tpr, thresholds = roc_curve(eval_labels, eval_losses)
        fpr = np.nan_to_num(fpr)
        tpr = np.nan_to_num(tpr)
        inv_fpr = 1 / fpr
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        if labels:
            ax.plot(tpr, inv_fpr, color='b', lw=2, label=f'{labels[0]}, AUC={roc_auc:.3f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        else:
            ax.plot(tpr, inv_fpr, color='b', lw=2, label=f'AUC={roc_auc:.2f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        ax.plot([1-i/10000 for i in range(10000)], [1/(1-i/10000) for i in range(10000)], color='gray', linestyle='--')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\epsilon_s$', fontsize=16)
        ax.set_ylabel(r'$\epsilon_b^{-1}$', fontsize=16)
        ax.set_ylim(1,1000)
        ax.legend(loc="upper right")
        ax.grid(True)
        plt.tight_layout()
        if savefig:
            fig.savefig(savefig, dpi=500)
        if show_plots:
            plt.show()

    def plot_roc_curves(self, test_dataloaders, labels, colors=['b','r','g','m'], savefig=None, show_plots=True):
        plt.clf()
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        aucs = []
        for i, test_dataloader in enumerate(test_dataloaders):
            eval_losses, eval_labels, roc_auc, inv_fpr_at_0_3 = self.eval_model(test_dataloader)
            aucs.append(roc_auc)
            fpr, tpr, thresholds = roc_curve(eval_labels, eval_losses)
            fpr = np.nan_to_num(fpr)
            tpr = np.nan_to_num(tpr)
            inv_fpr = 1 / fpr
            if labels:
                ax.plot(tpr, inv_fpr, color=colors[i], lw=2, label=f'{labels[i]}, AUC={roc_auc:.3f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
            else:
                ax.plot(tpr, inv_fpr, color=colors[i], lw=2, label=f'AUC={roc_auc:.2f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        ax.plot([1-i/10000 for i in range(10000)], [1/(1-i/10000) for i in range(10000)], color='gray', linestyle='--')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\epsilon_s$', fontsize=16)
        ax.set_ylabel(r'$\epsilon_b^{-1}$', fontsize=16)
        ax.set_ylim(1,1000)
        ax.legend(loc="upper right")
        ax.grid(True)
        for i, label in enumerate(labels):
            print( label+": "+str(aucs[i]) )
        plt.tight_layout()
        if savefig:
            fig.savefig(savefig, dpi=500)
        if show_plots:
            plt.show()

    def plot_latent_space_reps(self, test_dataloaders, labels, xlabels=None, ylims=None, savefig=None, show_plots=True):
        if xlabels is None:
            xlabels = [i for i in range(self.num_steps * self.latent_dim)]
        with torch.no_grad():
            for j, test_dataloader in enumerate(test_dataloaders):
                plt.clf()
                latent_spikes = []
                for data, _ in test_dataloader:
                    latent_spikes.append(self.encode(data).detach().cpu().numpy())
                ld = np.concatenate(latent_spikes, axis=0)  # (N, num_steps, latent_dim)
                ld = np.reshape(np.transpose(ld.mean(axis=0)), [self.num_steps * self.latent_dim])
                plt.bar([i for i in range(self.num_steps * self.latent_dim)], ld, facecolor='none', edgecolor='black', linewidth=2, label=labels[j])
                plt.xticks([i for i in range(self.num_steps * self.latent_dim)], xlabels, fontsize=14) # type: ignore
                plt.yticks(fontsize=14)
                plt.xlabel('latent dim at step $t$', fontsize=16)
                plt.ylabel('spiking activity', fontsize=16)
                plt.legend(loc='best', fontsize=16)
                if ylims is not None:
                    plt.ylim(ylims)
                if savefig:
                    plt.savefig(savefig, dpi=500, bbox_inches="tight")
                if show_plots:
                    plt.show()

    def plot_loss_epochs(self, log_yscale=False, savefig=None, show_plots=True):
        plt.clf()
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        epochs = [ i for i in range( len(self.loss_hist) ) ]
        ax.plot( epochs, self.loss_hist, color='black', lw=2, label='SNN-AE')
        ax.set_xlabel(r'Epoch', fontsize=16)
        ax.set_ylabel(r'Loss', fontsize=16)
        if log_yscale:
            ax.set_yscale('log')
        ax.legend(loc="best", fontsize=16)
        ax.tick_params(labelsize=14)
        ax.grid(True)
        if savefig:
            fig.savefig(savefig, dpi=500, bbox_inches="tight")
        if show_plots:
            plt.show()



# define Network
class SNNAEspike(nn.Module):
    
    def __init__( self, input_dim=None, beta=0.5, thresh=1.0, layers=[128,64], latent_dim=5, hidden_dim=128, lr=0.001 ):
        super().__init__()

        if input_dim is None:
            print("You need to define the `input_dim` parameter")
            sys.exit()
        
        # network params
        self.input_dim = input_dim
        self.beta = beta
        self.thresh = thresh
        self.encoder_layer_dims = layers.copy()
        self.decoder_layer_dims = layers.copy()
        self.decoder_layer_dims.reverse()
        self.num_layers = len(layers)
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.dtype = torch.float
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

        # init encoder layers
        self.encoder_layers = []
        self.encoder_layers.append( nn.Linear( self.input_dim, self.encoder_layer_dims[0] ) )
        self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
        if self.num_layers > 1:
            for i, _ in enumerate(self.encoder_layer_dims):
                if i == self.num_layers-1:
                    self.encoder_layers.append( nn.Linear( self.encoder_layer_dims[i], self.latent_dim )  )
                    self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
                else:
                    self.encoder_layers.append( nn.Linear( self.encoder_layer_dims[i], self.encoder_layer_dims[i+1] )  )
                    self.encoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )

        # init decoder layers
        self.decoder_layers = []
        self.decoder_layers.append( nn.Linear( self.latent_dim, self.decoder_layer_dims[0] ) )
        self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )
        if self.num_layers > 1:
            for i, _ in enumerate(self.decoder_layer_dims):
                if i == self.num_layers-1:
                    self.decoder_layers.append( nn.Linear( self.decoder_layer_dims[i], self.input_dim )  )
                    self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh*1000 ) )
                else:
                    self.decoder_layers.append( nn.Linear( self.decoder_layer_dims[i], self.decoder_layer_dims[i+1] )  )
                    self.decoder_layers.append( snn.Leaky( beta=self.beta, threshold=self.thresh ) )

        self.encoder_layers = nn.ModuleList( self.encoder_layers )
        self.decoder_layers = nn.ModuleList( self.decoder_layers )

        print(self.encoder_layers)
        print(self.decoder_layers)
        
        # send network to device
        self.to( self.device )

        # training
        self.loss = nn.MSELoss()
        self.loss_eval = nn.MSELoss( reduction='none' )
        self.lr = lr
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, betas=(0.9, 0.999))
        self.loss_hist = []
        self.spike_means = []

    def forward(self, x):

        # (N, steps, n_features)
        num_steps = x.shape[0]

        self.spikes = []

        # init hidden states at t=0
        mem_encode = [ lif.init_leaky() for i,lif in enumerate(self.encoder_layers) if i%2==1 ] # type: ignore
        mem_decode = [ lif.init_leaky() for i,lif in enumerate(self.decoder_layers) if i%2==1 ] # type: ignore

        # record the final layers
        spk_encode_rec = []
        mem_encode_rec = []
        spk_decode_rec = []
        mem_decode_rec = []

        for step in range(num_steps):
            cur_encode = self.encoder_layers[0]( x )
            spk_encode, mem_encode[0] = self.encoder_layers[1]( cur_encode, mem_encode[0] )
            self.spike_means.append( torch.mean( spk_encode ) )
            if self.num_layers > 1:
                for i in range(self.num_layers+1):
                    if i==0:
                        continue
                    cur_encode = self.encoder_layers[2*i]( spk_encode )
                    spk_encode, mem_encode[i] = self.encoder_layers[2*i+1]( cur_encode, mem_encode[i] )
                    self.spike_means.append( torch.mean( spk_encode ) )
            spk_encode_rec.append( spk_encode )

        for step in range(num_steps):
            cur_decode = self.decoder_layers[0]( spk_encode_rec[step] )
            spk_decode, mem_decode[0] = self.decoder_layers[1]( cur_decode, mem_decode[0] )
            self.spike_means.append( torch.mean( spk_decode ) )
            if self.num_layers > 1:
                for i in range(self.num_layers+1):
                    if i==0:
                        continue
                    cur_decode = self.decoder_layers[2*i]( spk_decode )
                    spk_decode, mem_decode[i] = self.decoder_layers[2*i+1]( cur_decode, mem_decode[i] )
                    self.spike_means.append( torch.mean( spk_decode ) )

        return torch.mean(spk_decode, 1) # type: ignore

    def train_model(self, dataloader, num_epochs=10):
        # loop epochs
        for epoch in range(num_epochs):
            train_batch = iter(dataloader)
            epoch_loss = 0
            n_events_in_epoch = 0
            for data, _ in train_batch:
                data = data.to(self.device)
                self.train()
                mem_rec = self.forward( data )
                loss_val = self.loss( mem_rec, torch.mean( data, 1 ) )
                self.optimizer.zero_grad()
                loss_val.backward()
                self.optimizer.step()        
                epoch_loss += loss_val.detach().item()
                n_events_in_epoch += 1
            epoch_loss = epoch_loss / n_events_in_epoch
            self.loss_hist.append( epoch_loss )

    def eval_model(self, test_dataloader):
        self.eval()
        eval_losses = []
        eval_labels = []
        eval_batch = iter(test_dataloader)
        with torch.no_grad():
            for data, labels in eval_batch:
                data = data.to(self.device)
                spk_rec = self.forward( data )
                loss_vals = self.loss_eval( spk_rec, torch.mean( data, 1 ) )
                eval_losses.append( loss_vals.detach().cpu().numpy().sum(axis=-1) )
                eval_labels.append( labels.detach().cpu().numpy() )
        eval_losses = np.concatenate( eval_losses, axis=-1 ).reshape(-1)
        eval_labels = np.concatenate( eval_labels, axis=-1 ).reshape(-1)
        fpr, tpr, thresholds = roc_curve( eval_labels, eval_losses )
        roc_auc = auc(fpr, tpr)
        inv_fpr = 1 / fpr
        target_tpr = 0.3
        index = np.argmin(np.abs(tpr - target_tpr))
        inv_fpr_at_0_3 = inv_fpr[index]
        return tpr, inv_fpr, roc_auc, inv_fpr_at_0_3

    def eval_sparsity(self, test_dataloader):
        self.eval()
        eval_batch = iter(test_dataloader)
        eval_spikes = []
        with torch.no_grad():
            for data, labels in eval_batch:
                data = data.to(self.device)
                spk_rec = self.forward( data )
                if len(self.spike_means) > 0:
                    eval_spikes.append( torch.stack(self.spike_means).detach().cpu().mean().item() )
        return float(np.mean(eval_spikes)) if eval_spikes else 0.0

    def plot_roc_curve(self, test_dataloader, labels=None, savefig=None):
        eval_losses, eval_labels, roc_auc, inv_fpr_at_0_3 = self.eval_model(test_dataloader)
        fpr, tpr, thresholds = roc_curve(eval_labels, eval_losses)
        fpr = np.nan_to_num(fpr)
        tpr = np.nan_to_num(tpr)
        inv_fpr = 1 / fpr
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        if labels:
            ax.plot(tpr, inv_fpr, color='b', lw=2, label=f'{labels[0]}, AUC={roc_auc:.3f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        else:
            ax.plot(tpr, inv_fpr, color='b', lw=2, label=f'AUC={roc_auc:.2f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        ax.plot([1-i/10000 for i in range(10000)], [1/(1-i/10000) for i in range(10000)], color='gray', linestyle='--')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\epsilon_s$', fontsize=16)
        ax.set_ylabel(r'$\epsilon_b^{-1}$', fontsize=16)
        ax.set_ylim(1,1000)
        ax.legend(loc="upper right")
        ax.grid(True)
        if savefig:
            fig.savefig(savefig, dpi=500)
        plt.show()

    def plot_roc_curves(self, test_dataloaders, labels, colors=['b','r','g','m'], savefig=None):
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        aucs = []
        for i, test_dataloader in enumerate(test_dataloaders):
            eval_losses, eval_labels, roc_auc, inv_fpr_at_0_3 = self.eval_model(test_dataloader)
            aucs.append(roc_auc)
            fpr, tpr, thresholds = roc_curve(eval_labels, eval_losses)
            fpr = np.nan_to_num(fpr)
            tpr = np.nan_to_num(tpr)
            inv_fpr = 1 / fpr
            if labels:
                ax.plot(tpr, inv_fpr, color=colors[i], lw=2, label=f'{labels[i]}, AUC={roc_auc:.3f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
            else:
                ax.plot(tpr, inv_fpr, color=colors[i], lw=2, label=f'AUC={roc_auc:.2f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        ax.plot([1-i/10000 for i in range(10000)], [1/(1-i/10000) for i in range(10000)], color='gray', linestyle='--')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\epsilon_s$', fontsize=16)
        ax.set_ylabel(r'$\epsilon_b^{-1}$', fontsize=16)
        ax.set_ylim(1,1000)
        ax.legend(loc="upper right")
        ax.grid(True)
        for i, label in enumerate(labels):
            print( label+": "+str(aucs[i]) )
        if savefig:
            fig.savefig(savefig, dpi=500)
        plt.show()

    def plot_loss_epochs(self, log_yscale=False, savefig=None):
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        epochs = [ i for i in range( len(self.loss_hist) ) ]
        ax.plot( epochs, self.loss_hist, color='b', lw=2, label='Training loss')
        ax.set_xlabel(r'Epoch', fontsize=16)
        ax.set_ylabel(r'Loss', fontsize=16)
        if log_yscale:
            ax.set_yscale('log')
        ax.grid(True)
        if savefig:
            fig.savefig(savefig, dpi=500)
        plt.show()





# define Network
class AE(nn.Module):
    
    def __init__( self, input_dim=None, layers=[128,64], latent_dim=5, hidden_dim=128, lr=0.001, quant=False, qpr=8 ):
        super().__init__()
        # network params
        self.input_dim = input_dim
        self.encoder_layer_dims = layers.copy()
        self.decoder_layer_dims = layers.copy()
        self.decoder_layer_dims.reverse()
        self.num_layers = len(layers)
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.quant = quant
        self.qpr = qpr
        self.dtype = torch.float
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

        if self.input_dim is None:
            print("You need to define the `input_dim` parameter")
            sys.exit()

        if not self.quant:
            # init encoder layers
            self.encoder_layers = []
            self.encoder_layers.append( nn.Linear( self.input_dim, self.encoder_layer_dims[0] ) )
            self.encoder_layers.append( nn.ReLU() )
            if self.num_layers > 1:
                for i, _ in enumerate(self.encoder_layer_dims):
                    if i == self.num_layers-1:
                        self.encoder_layers.append( nn.Linear( self.encoder_layer_dims[i], self.latent_dim )  )
                    else:
                        self.encoder_layers.append( nn.Linear( self.encoder_layer_dims[i], self.encoder_layer_dims[i+1] )  )
                        self.encoder_layers.append( nn.ReLU() )
        
            # init decoder layers
            self.decoder_layers = []
            self.decoder_layers.append( nn.Linear( self.latent_dim, self.decoder_layer_dims[0] ) )
            self.decoder_layers.append( nn.ReLU() )
            if self.num_layers > 1:
                for i, _ in enumerate(self.decoder_layer_dims):
                    if i == self.num_layers-1:
                        self.decoder_layers.append( nn.Linear( self.decoder_layer_dims[i], self.input_dim )  )
                    else:
                        self.decoder_layers.append( nn.Linear( self.decoder_layer_dims[i], self.decoder_layer_dims[i+1] )  )
                        self.decoder_layers.append( nn.ReLU() )
        else:
            import brevitas.nn as qnn # type: ignore
            self.quant_input = qnn.QuantIdentity(bit_width=self.qpr, return_quant_tensor=True)
            # init encoder layers
            self.encoder_layers = []
            self.encoder_layers.append( qnn.QuantLinear(self.input_dim, self.encoder_layer_dims[0], bias=True, weight_bit_width=self.qpr) )
            self.encoder_layers.append( qnn.QuantReLU(bit_width=self.qpr, return_quant_tensor=True) )
            if self.num_layers > 1:
                for i, _ in enumerate(self.encoder_layer_dims):
                    if i == self.num_layers-1:
                        self.encoder_layers.append( qnn.QuantLinear(self.encoder_layer_dims[i], self.latent_dim, bias=True, weight_bit_width=self.qpr)  )
                    else:
                        self.encoder_layers.append( qnn.QuantLinear(self.encoder_layer_dims[i], self.encoder_layer_dims[i+1], bias=True, weight_bit_width=self.qpr)  )
                        self.encoder_layers.append( qnn.QuantReLU(bit_width=self.qpr, return_quant_tensor=True) )
    
            # init decoder layers
            self.decoder_layers = []
            self.decoder_layers.append( qnn.QuantLinear(self.latent_dim, self.decoder_layer_dims[0], bias=True, weight_bit_width=self.qpr) )
            self.decoder_layers.append( qnn.QuantReLU(bit_width=self.qpr, return_quant_tensor=True) )
            if self.num_layers > 1:
                for i, _ in enumerate(self.decoder_layer_dims):
                    if i == self.num_layers-1:
                        self.decoder_layers.append( qnn.QuantLinear(self.decoder_layer_dims[i], self.input_dim, bias=True, weight_bit_width=self.qpr) )
                    else:
                        self.decoder_layers.append( qnn.QuantLinear(self.decoder_layer_dims[i], self.decoder_layer_dims[i+1], bias=True, weight_bit_width=self.qpr)  )
                        self.decoder_layers.append( qnn.QuantReLU(bit_width=self.qpr, return_quant_tensor=True) )

        self.encoder_layers = nn.ModuleList( self.encoder_layers )
        self.decoder_layers = nn.ModuleList( self.decoder_layers )

        print(self.encoder_layers)
        print(self.decoder_layers)
        
        # send network to device
        self.to( self.device )

        # training
        self.loss = nn.MSELoss()
        self.loss_eval = nn.MSELoss( reduction='none' )
        self.lr = lr
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, betas=(0.9, 0.999))
        self.loss_hist = []

    def forward(self, x):
        if self.quant:
            x = self.quant_input( x )
        for l in self.encoder_layers:
            x = l(x)
        for l in self.decoder_layers:
            x = l(x)
        return x

    def train_model(self, dataloader, num_epochs=10):
        # loop epochs
        for epoch in range(num_epochs):
            train_batch = iter(dataloader)
            epoch_loss = 0
            n_events_in_epoch = 0
            for data, _ in train_batch:
                data = data.to(self.device)
                self.train()
                mem_rec = self( data )
                loss_val = self.loss( mem_rec, data )
                self.optimizer.zero_grad()
                loss_val.backward()
                self.optimizer.step()        
                epoch_loss += loss_val.detach().item()
                n_events_in_epoch += 1
            epoch_loss = epoch_loss / n_events_in_epoch
            self.loss_hist.append( epoch_loss )

    def eval_model(self, test_dataloader):
        self.eval()
        eval_losses = []
        eval_labels = []
        eval_batch = iter(test_dataloader)
        with torch.no_grad():
            for data, labels in eval_batch:
                data = data.to(self.device)
                mem_rec = self.forward( data )
                loss_vals = self.loss_eval( mem_rec, data )
                eval_losses.append( loss_vals.detach().cpu().numpy().sum(axis=-1) )
                eval_labels.append( labels.detach().cpu().numpy() )
        eval_losses = np.concatenate( eval_losses, axis=-1 ).reshape(-1)
        eval_labels = np.concatenate( eval_labels, axis=-1 ).reshape(-1)
        fpr, tpr, thresholds = roc_curve( eval_labels, eval_losses )
        roc_auc = auc(fpr, tpr)
        inv_fpr = 1 / fpr
        target_tpr = 0.3
        index = np.argmin(np.abs(tpr - target_tpr))
        inv_fpr_at_0_3 = inv_fpr[index]
        return tpr, inv_fpr, roc_auc, inv_fpr_at_0_3

    def plot_roc_curve(self, test_dataloader, labels=None, savefig=None):
        eval_losses, eval_labels, roc_auc, inv_fpr_at_0_3 = self.eval_model(test_dataloader)
        fpr, tpr, thresholds = roc_curve(eval_labels, eval_losses)
        fpr = np.nan_to_num(fpr)
        tpr = np.nan_to_num(tpr)
        inv_fpr = 1 / fpr
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        if labels:
            ax.plot(tpr, inv_fpr, color='b', lw=2, label=f'{labels[0]}, AUC={roc_auc:.3f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        else:
            ax.plot(tpr, inv_fpr, color='b', lw=2, label=f'AUC={roc_auc:.2f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        ax.plot([1-i/10000 for i in range(10000)], [1/(1-i/10000) for i in range(10000)], color='gray', linestyle='--')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\epsilon_s$', fontsize=16)
        ax.set_ylabel(r'$\epsilon_b^{-1}$', fontsize=16)
        ax.set_ylim(1,1000)
        ax.legend(loc="upper right")
        ax.grid(True)
        if savefig:
            fig.savefig(savefig, dpi=500)
        plt.show()

    def plot_roc_curves(self, test_dataloaders, labels, colors=['b','r','g','m'], savefig=None):
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        aucs = []
        for i, test_dataloader in enumerate(test_dataloaders):
            eval_losses, eval_labels, roc_auc, inv_fpr_at_0_3 = self.eval_model(test_dataloader)
            aucs.append(roc_auc)
            fpr, tpr, thresholds = roc_curve(eval_labels, eval_losses)
            fpr = np.nan_to_num(fpr)
            tpr = np.nan_to_num(tpr)
            inv_fpr = 1 / fpr
            if labels:
                ax.plot(tpr, inv_fpr, color=colors[i], lw=2, label=f'{labels[i]}, AUC={roc_auc:.3f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
            else:
                ax.plot(tpr, inv_fpr, color=colors[i], lw=2, label=f'AUC={roc_auc:.2f}, $\epsilon_b^{{(0.3)}}$={inv_fpr_at_0_3:.0f}') # type: ignore
        ax.plot([1-i/10000 for i in range(10000)], [1/(1-i/10000) for i in range(10000)], color='gray', linestyle='--')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\epsilon_s$', fontsize=16)
        ax.set_ylabel(r'$\epsilon_b^{-1}$', fontsize=16)
        ax.set_ylim(1,1000)
        ax.legend(loc="upper right")
        ax.grid(True)
        for i, label in enumerate(labels):
            print( label+": "+str(aucs[i]) )
        if savefig:
            fig.savefig(savefig, dpi=500)
        plt.show()

    def plot_loss_epochs(self, log_yscale=False, savefig=None, show_plots=True):
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_box_aspect(1)
        epochs = [ i for i in range( len(self.loss_hist) ) ]
        ax.plot( epochs, self.loss_hist, color='black', lw=2, label='DNN-AE')
        ax.set_xlabel(r'Epoch', fontsize=16)
        ax.set_ylabel(r'Loss', fontsize=16)
        ax.tick_params(labelsize=14)
        if log_yscale:
            ax.set_yscale('log')
        ax.legend(loc="best", fontsize=16)
        ax.grid(True)
        if savefig:
            fig.savefig(savefig, dpi=500, bbox_inches="tight")
        if show_plots:
            plt.show()