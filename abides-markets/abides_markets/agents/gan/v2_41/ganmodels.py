# This is a ganmodel v2_41, it uses the same features and architecture of pubblished module, but with some time-based features:
#    (exec_imbalance in minutes) and discrete snapshots (5 sec between each snapshot)
# No curriculum learning, and lookback history of 5 steps.
import os
import argparse
import warnings
import random

from argparse import ArgumentParser, Namespace
from collections import OrderedDict
from matplotlib import pyplot as plt

import seaborn as sns
import pytorch_lightning as pl
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from pytorch_lightning.core import LightningModule
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

# tensorboard logger here
from pytorch_lightning.loggers import TensorBoardLogger

# contains the models and possibly the needed utils
from typing import List
from scripts.ganworldagent import config
from abides_markets.agents.gan.v2_41 import gan_utils
from abides_markets.agents.gan import gan_orderbook_batch
from scripts.ganworldagent import interrarival_time

abides_test = False
warnings.filterwarnings("ignore")
sns.set(rc={"figure.figsize": (7.7, 4.13)})

# Defaulta folders where we store/load models, training data, scalers and needed files
ROOT_PATH = "/home/ec2-user/project/abides-jpmc-private/"
MODEL_BASE_PATH = "/home/ec2-user/gan_worldagent_models/"
INPUT_DATADIR = "efs/ITCH/replay/"
LOG_DIR = MODEL_BASE_PATH + "gan_logs/"

# percentage of samples for training.
# Training = TRAIN_VALIDATION_SPLIT*samples;
# Validation = (1-TRAIN_VALIDATION_SPLIT)*samples
TRAIN_VALIDATION_SPLIT = 0.8

# NOTE the gan version should be equal to the parent folder
# Here we have "v2_41" as the gan is inside: abides_markets.agents.gan.v2_41
GAN_VERSION_NAME = "v2_41"


def inverse_sigmoid_decay(i, k=45):
    return k / (k + np.exp(i / k))


# my checkpoint


class MyPeriodicCheckpoint(ModelCheckpoint):
    def __init__(self, every: int):
        super().__init__()
        self.every = every

    def on_train_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, *args, **kwargs
    ):
        if pl_module.current_epoch % self.every == 0:
            assert pl_module.model_path is not None
            current_path = pl_module.model_path + "checkpoints/"
            os.makedirs(current_path, exist_ok=True)
            current_path += f"model_{pl_module.current_epoch}.ckpt"
            trainer.save_checkpoint(current_path)


# useful module to create a view of a tensor inside a sequential
class ViewModule(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x):
        return x.view(*self.args)


# use LSTM to create a "latent" history and take last output
class LstmSequence(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_dim,
        dropout=0.0,
        num_layers=1,
        batch_first=True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_dim,
            dropout=dropout,
            num_layers=num_layers,
            batch_first=batch_first,
        )

    def forward(self, x):
        out = self.lstm(x)[0]
        # batch, sequence lenght, dim-size
        # take only last sequence element
        out_forward = out[:, -1, : self.hidden_dim]
        return out_forward


# NOTE: GENERATOR I/O
# Generator takes as input `k` last market snapshots, each one with `n_features` values (See gan_utils.state_features)
# Generator outputs `n_generated_orders`, each one with `o_features` values (See gan_utils.order_features)
class Generator(nn.Module):
    def __init__(
        self,
        n_features,
        rawloader,
        order_features=4,
        noise_dimension=75,
        lstm_hidden_dim=75,
        dropout=0.5,
        n_generated_orders=1,
    ):
        super().__init__()
        self.noise_dimension = noise_dimension
        self.order_features = order_features
        self.rawloader = rawloader

        self.lstm = LstmSequence(
            input_size=(n_features - order_features) - 1, hidden_dim=lstm_hidden_dim
        )
        self.main = nn.Sequential(
            nn.Linear(
                in_features=lstm_hidden_dim + noise_dimension,
                out_features=(order_features) * n_generated_orders * 100,
            ),
            nn.BatchNorm1d((order_features) * 100),
            nn.ReLU(),
            ViewModule(-1, 100, n_generated_orders, order_features),
            nn.Upsample(scale_factor=2),
            nn.Dropout(dropout),
            nn.Upsample(scale_factor=2),
            self._tconv_block(100, 32, 3, 1, 1),
            self._tconv_block(32, 16, 3, 1, 1),
            self._tconv_block(16, 8, 3, 1, 1),
            nn.MaxPool2d(2),
            nn.ConvTranspose2d(8, 1, 3, 1, 1),
            nn.Tanh(),
            nn.MaxPool2d(2),
            ViewModule(-1, 1, order_features),
        )

    def _tconv_block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def simulate_next_orderbook_states(self, x_hat, y, orderbooks, exec_vols):
        """simulate the next orderbook states starting from predicted next order y_hat.

        The simulation of next orderbook is used to avoid that generated orders bring us to un-realistic market states.

        NOTE: this method and the orderbook is quite complex, we should see how to simplify it.
        """
        # detach predicted y to compute the next orderbook states
        y_hat = y.clone().detach()

        # convert data for the history SELL_BUY_FLAG as required in the input
        y_hat[:, :, -1][y_hat[:, :, -1] < 0] = -1  # BID
        y_hat[:, :, -1][y_hat[:, :, -1] >= 0] = 1  # ASK
        # convert TYPE as required in the input
        y_hat[:, :, -2][y_hat[:, :, -2] <= -0.33] = -1  # DELETE
        y_hat[:, :, -2][y_hat[:, :, -2] >= 0.33] = 1  # ADD LIMIT
        y_hat[:, :, -2][
            (y_hat[:, :, -2] > -0.33) & (y_hat[:, :, -2] < 0.33)
        ] = 0  # MARKET ORDER
        # SIZE type
        y_hat[:, :, -3][y_hat[:, :, -3] < 0] = -1  # 100s
        y_hat[:, :, -3][y_hat[:, :, -3] >= 0] = 1  # not 100s

        # normalize depth and del_depth
        # NOTE: the spread id is hardcode, be aware if we change the feature set!!
        for ind, scaler in [
            (0, self.rawloader.torch_scalers["depth"]),
            (1, self.rawloader.torch_scalers["del_depth"]),
            (2, self.rawloader.torch_scalers["SIZE"]),
            (3, self.rawloader.torch_scalers["SIZE100s"]),
        ]:
            y_hat[:, :, ind] = torch.round((y_hat[:, :, ind] - scaler[0]) / scaler[1])

        # fix the max depth to the spread if needed
        # id = 4 is the norm_factor which is -1 for BID and 1 for ASK
        prev_spread = gan_orderbook_batch.TorchOrderbook.spread(orderbooks)
        side_mult = y_hat[:, :, -1]
        y_hat[:, 0, 0] = torch.max(y_hat[:, 0, 0], -(prev_spread - 1))
        # fix the del_depth to positive numbers only
        y_hat[:, :, 1][y_hat[:, :, 1] < 0] = 0

        # compute original quantities
        quantities = (
            y_hat[:, :, 2] * (y_hat[:, :, -3] == 1)
            + y_hat[:, :, 3] * (y_hat[:, :, -3] == -1) * 100
        )

        # compute depth and del_depth
        near_touch = orderbooks[:, 0, 0, :1] * (y_hat[:, :, -1] == -1)  # best bid
        near_touch += orderbooks[:, 1, 0, :1] * (y_hat[:, :, -1] == 1)  # best ask
        lo_prices = near_touch + (side_mult * y_hat[:, :, 0])
        del_prices = near_touch + (side_mult * y_hat[:, :, 1])

        prev_midprice = gan_orderbook_batch.TorchOrderbook.midprice(orderbooks)

        # update orderbooks
        orderbooks = gan_orderbook_batch.TorchOrderbook.add_orders(
            orderbooks,
            lo_prices,
            quantities,
            y_hat[:, :, -1],
            del_prices,
            quantities,
            y_hat[:, :, -2],
        )

        # get new features now:
        imbalance_5 = gan_orderbook_batch.TorchOrderbook.imbalance_n(orderbooks, 5)
        imbalance_1 = gan_orderbook_batch.TorchOrderbook.imbalance_n(orderbooks, 1)
        vols_1 = (
            gan_orderbook_batch.TorchOrderbook.vols_n(orderbooks, 1)
            * self.rawloader.torch_scalers["vols_1"][1]
            + self.rawloader.torch_scalers["vols_1"][0]
        )
        vols_5 = (
            gan_orderbook_batch.TorchOrderbook.vols_n(orderbooks, 5)
            * self.rawloader.torch_scalers["vols_5"][1]
            + self.rawloader.torch_scalers["vols_5"][0]
        )

        spread = gan_orderbook_batch.TorchOrderbook.spread(orderbooks)
        midprice = gan_orderbook_batch.TorchOrderbook.midprice(orderbooks)
        returns_1 = ((midprice / prev_midprice) - 1) * gan_utils.RETURNS_SCALER
        returns_50 = ((midprice / x_hat[:, 0, -1]) - 1) * gan_utils.RETURNS_SCALER

        # compute exec imbalance in the last 256 ticks
        # print("y_hat size", y_hat[0, :, 2])
        bid_execs = quantities * (y_hat[:, :, -1] == -1) * (y_hat[:, :, -2] == 0)
        ask_execs = quantities * (y_hat[:, :, -1] == 1) * (y_hat[:, :, -2] == 0)
        new_exec_vols = torch.unsqueeze(torch.cat((bid_execs, ask_execs), dim=1), dim=1)
        # print("exec vols", new_exec_vols[0, ::])
        exec_vols = torch.cat((exec_vols, new_exec_vols), dim=1)

        # TODO: this is a bad approximation... to fix for multiple stocks.
        # exec 256 and exec 64
        sum_vols256 = torch.sum(exec_vols[:, -256:, :], dim=1)
        exec_imbalance256 = sum_vols256[:, 0] / (sum_vols256[:, 0] + sum_vols256[:, 1])
        exec_imbalance256 = torch.nan_to_num(exec_imbalance256, nan=0.5)

        sum_vols128 = torch.sum(exec_vols[:, -128:, :], dim=1)
        exec_imbalance128 = sum_vols128[:, 0] / (sum_vols128[:, 0] + sum_vols128[:, 1])
        exec_imbalance128 = torch.nan_to_num(exec_imbalance128, nan=0.5)

        # normalize spread before adding it to the solution
        spread = (
            spread * self.rawloader.torch_scalers["spread"][1]
            + self.rawloader.torch_scalers["spread"][0]
        )
        # normalized again the depth, del_depth, sizes
        for ind, scaler in [
            (0, self.rawloader.torch_scalers["depth"]),
            (1, self.rawloader.torch_scalers["del_depth"]),
            (2, self.rawloader.torch_scalers["SIZE"]),
            (3, self.rawloader.torch_scalers["SIZE100s"]),
        ]:
            y_hat[:, :, ind] = y_hat[:, :, ind] * scaler[1] + scaler[0]

        state_features = torch.stack(
            (
                imbalance_1,
                imbalance_5,
                exec_imbalance128,
                exec_imbalance256,
                vols_1,
                vols_5,
                spread,
                returns_1,
                returns_50,
                midprice,
            ),
            dim=1,
        )
        state_features = torch.unsqueeze(state_features, dim=1)
        # we concatenate the output of the GAN model (y_hat) + feature state computed thorugh the orderbook + the last timeslots from the current x

        y_hat_w_state = torch.cat((y_hat, state_features), dim=2)
        y_w_state = torch.cat((y, state_features), dim=2)
        return y_hat_w_state, y_w_state

    def forward(self, input_data):
        """The input_data here is : x, orderbook_at_x, autoregressive-steps"""
        x, orderbooks, exec_vols, steps = input_data
        # produce multiple outputs
        x_hat = x

        outs = []
        for i in range(steps):
            # take all state features, expect the last one (midprice used for testing)
            lstm_out = self.lstm(x_hat[:, :, self.order_features : -1])
            z = torch.randn(x.shape[0], self.noise_dimension)
            z = z.type_as(x)  # allocate to same device in case
            lstm_noise = torch.cat((lstm_out, z), dim=1)
            y = self.main(lstm_noise)

            # when we employ the model in test / simulation we don't need to generate a new orderbook state
            # we use directly abides for the simulation, and we just take the next order.
            if abides_test:
                return y

            ## SIMULATE ORDERBOOK NEXT STATE ##
            y_hat_w_state, y_w_state = self.simulate_next_orderbook_states(
                x_hat, y, orderbooks, exec_vols
            )

            # append the new state to the current history x_hat
            x_hat = torch.cat((x_hat[:, 1:, :], y_hat_w_state), dim=1)
            # append the prediceted y with state in the generated data
            outs.append(y_w_state)

        if steps > 1:
            return torch.cat(outs, dim=1)
        else:
            return outs[0]


# NOTE: DISCRIMINATOR I/O
# Generator takes as input `k` last market snapshots, each one with order + state features.
# It evaluates both generate order and state.


class Discriminator(nn.Module):
    def __init__(
        self,
        n_features,
        order_features=4,
        lstm_hidden_dim=200,
    ):
        super().__init__()
        self.lstm = LstmSequence(input_size=n_features - 1, hidden_dim=lstm_hidden_dim)
        self.main = nn.Sequential(
            nn.Linear(in_features=lstm_hidden_dim, out_features=256 * 3),
            nn.LayerNorm((256 * 3,)),
            nn.ReLU(),
            ViewModule(-1, 3, 16, 16),
            self._conv_block(3, 128, 3, 1),
            self._conv_block(128, 64, 3, 1),
            self._conv_block(64, 32, 3, 1),
            ViewModule(-1, 32 * 16 * 16),
            nn.Linear(in_features=32 * 16 * 16, out_features=order_features),
        )

    def _conv_block(self, in_channels, out_channels, kernel_size, padding):
        return nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=padding,
            ),
            nn.LayerNorm((out_channels, 16, 16)),
            nn.ReLU(),
        )

    def forward(self, x):
        lstm_out = self.lstm(x)
        out = self.main(lstm_out)
        return out


class LOBGAN(LightningModule):
    def __init__(
        self,
        featureset: gan_utils.FeatureSet,
        lookback_window: int,  # the history to use in the state
        input_datadir: str,  # path to the input pickle files / straining data
        model_base_path: str,  # path where we can save models and parameter
        ticker: str,  # the ticker to train
        critic_iterations: int = 5,  # number of critic operations
        dates: list = None,  # the dates to load, if None loads all the available dates
        noise_dim: int = 75,  # noise size
        batch_size: int = 64,
        lambda_gp: int = 5,
        curriculum_execution: bool = True,
        debug: bool = False,
        rawloader=None,
        gan_version: str = GAN_VERSION_NAME,
        gpus: int = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        # dataloader parameters
        # input_datadir : str,   # path to the input pickle files / training data
        # model_base_path : str,   # path where we can save models and parameter
        self.dates = dates
        self.input_datadir = input_datadir
        self.model_base_path = model_base_path
        self.gan_version = gan_version

        # last batch predicted orders
        self.curriculum_execution = curriculum_execution
        self.curriculum_decay = inverse_sigmoid_decay
        self.curepoch_predicted_orders = []

        self.ticker = ticker
        self.featureset = featureset  # define features for the model and data loader
        self.lookback_window = lookback_window

        self.n_features = len(self.featureset.all_features())
        self.all_features = self.featureset.all_features()
        self.order_features = self.featureset.order_features()
        self.n_order_features = len(self.order_features)
        self.gpus = gpus
        self.noise_dim = noise_dim
        self.batch_size = batch_size
        self.critic_iterations = critic_iterations
        self.lambda_gp = lambda_gp
        self.debug = debug

        # create paths
        self.create_paths_and_store_info()

        # data download in prepare_data()
        if rawloader is not None:
            self.rawloader = rawloader
        else:
            self.rawloader = gan_utils.RAWDataLoader(
                self.input_datadir,
                self.model_path,
                ticker=self.ticker,
                featureset=self.featureset,
                dates=self.dates,
                debug=self.debug,
                cache=False,
                gpus=self.gpus,
            )

        # fit interrarival times
        self.fit_interrarival_times()

        # create generator and discriminator
        self.generator = Generator(
            self.n_features, self.rawloader, self.n_order_features, self.noise_dim
        )
        self.discriminator = Discriminator(self.n_features, self.n_order_features)

    def fit_interrarival_times(self):
        """Fit (if they do not exist) the interratival times."""
        if not os.path.exists(os.path.join(self.model_path, f"interarrival_times")):
            interrarival_time.fit_interrarival_times(
                self.input_datadir, self.ticker, self.model_path
            )

    def create_paths_and_store_info(self):
        """create the paths for temporany data and models"""
        hyperpars = "\n".join(
            [str(x) + " : " + str(self.hparams[x]) for x in self.hparams.keys()]
        )
        self.model_path = (
            self.model_base_path
            + self.ticker
            + "/"
            + self.featureset.name
            + "_lb"
            + str(self.lookback_window)
            + "_"
            + str(self.dates)
            + "_"
            + self.gan_version
            + "/"
        )

        os.makedirs(self.model_path, exist_ok=True)
        # save hyperparmeters
        with open(self.model_path + "hyperpars.txt", "w") as handle:
            handle.write(hyperpars)

    #### DATA Prepare ####
    def prepare_data(self):
        """lighting function that loads the dataset and prepare it"""
        # download / load and pre-process data
        self.rawloader.load()

    def setup(self, stage):
        """splitting dataset in training and validation set"""
        # NOTE: process and split in setup()
        self.train_data_loader = gan_utils.GANDataLoader(
            self.rawloader,
            lookback_window=self.lookback_window,
            portion_of_data=(0, 0.8),
        )
        self.val_data_loader = gan_utils.GANDataLoader(
            self.rawloader,
            lookback_window=self.lookback_window,
            portion_of_data=(0.8, 1),
        )  # keep 20% for validation

        print("Train len:", len(self.train_data_loader))
        print("Val len:", len(self.val_data_loader))

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_data_loader,
            batch_size=self.batch_size,
            drop_last=True,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_data_loader,
            batch_size=self.batch_size,
            drop_last=True,
            shuffle=False,
        )

    def debug_print(self, *args):
        if self.debug:
            print(args)

    #### Optmizer and Running code ####

    def forward(self, x):
        return self.generator(x)

    def __gradient_penalty(self, real_trades, fake_trades):
        real_trades, fake_trades = real_trades[:, :, :-1], fake_trades[:, :, :-1]
        batch_size = real_trades.shape[0]

        # Calculate interpolation
        alpha = torch.rand(batch_size, 1, 1, device=self.device)
        alpha = alpha.expand_as(real_trades)

        # NEW:
        differences = fake_trades - real_trades
        interpolated = real_trades + (alpha * differences)

        interpolated.requires_grad = True
        # Pass interpolated data through Critic
        # this following command is used to avoid problems when computing gp with LSTM
        with torch.backends.cudnn.flags(enabled=False):
            prob_interpolated = self.discriminator(interpolated)

        # Calculate gradients of probabilities with respect to examples
        gradients = torch.autograd.grad(
            outputs=prob_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones(prob_interpolated.size()).to(self.device),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        # Gradients have shape (batch_size, num_channels, series length),
        # here we flatten to take the norm per example for every batch
        gradients = gradients.reshape(batch_size, -1)

        # Derivatives of the gradient close to 0 can cause problems because of the
        # square root, so manually calculate norm and add epsilon
        gradients_norm = torch.sqrt(torch.sum(gradients**2, dim=1) + 1e-12)

        # Return gradient penalty
        return ((gradients_norm - 1) ** 2).mean()

    # optimizers
    def configure_optimizers(self):
        """optimizer to fit the two GANs"""
        lr = 1e-4
        d_b1 = 0.9
        d_b2 = 0.999
        g_b1 = 0.5
        g_b2 = 0.9

        opt_g = torch.optim.Adam(self.generator.parameters(), lr=lr, betas=(d_b1, d_b2))
        opt_d = torch.optim.Adam(
            self.discriminator.parameters(), lr=lr, betas=(g_b1, g_b2)
        )
        return (
            {"optimizer": opt_g, "frequency": 1},
            {"optimizer": opt_d, "frequency": self.critic_iterations},
        )

    def check_for_nan(self, in_tensor, out_tensor):
        if self.debug and (out_tensor.isnan().any() or in_tensor.isnan().any()):
            print("Error in the")
            print("input" if out_tensor.isnan().any() else "output")
            print("---")
            print("Input:", in_tensor.shape)
            print("Output:", out_tensor.shape)
            print("Input:", in_tensor)
            print("Output:", out_tensor)
            exit()

    def training_step(self, batch, batch_idx, optimizer_idx):
        # x -> history
        # y -> next order to generate
        (x, orderbooks, exec_vols), y = batch

        steps = 1
        # ---- autoregressive steps --- #
        # we reach at epoch 400 --> 100 autoregressive steps!
        # if self.curriculum_execution:# and self.current_epoch >= 35:
        #    steps = 1 #(self.current_epoch + 1) * 5 #
        # reduce the size of y to comply with the number of steps
        # for example we just take the next 2 future orders if steps=2
        y = y[:, :steps, :]

        self.log("steps", steps, on_step=False, on_epoch=True, logger=True)

        # train generator
        if optimizer_idx == 0:

            # generate new trade
            self.debug_print("Generator input:", x.shape)
            y_hat = self.generator((x, orderbooks, exec_vols, steps))

            self.check_for_nan(x, y_hat)
            self.debug_print("Generator output:", y_hat.shape)
            full_y_hat = torch.cat((x, y_hat), dim=1)  # merge on lookback
            self.debug_print("Generator merged output:", full_y_hat.shape)

            # reshape -1 because we have several output for the discrminator here, one for each feature
            # minus loss we want to predict all of them as true!
            discr_output = self.discriminator(full_y_hat[:, :, :-1])
            self.check_for_nan(full_y_hat, discr_output)
            self.debug_print("Discriminator output:", discr_output.shape)
            self.debug_print("Reshaped discr output:", discr_output.reshape(-1).shape)

            g_loss = -torch.mean(discr_output.reshape(-1))
            tqdm_dict = {"g_loss": g_loss}
            #
            self.log("g_loss", g_loss, on_step=False, on_epoch=True, logger=True)
            output = OrderedDict({"loss": g_loss, "progress_bar": tqdm_dict})
            return output

        # train discriminator
        # Measure discriminator's ability to classify real from generated samples
        elif optimizer_idx == 1:
            # generate new t xde
            y_hat = self.generator((x, orderbooks, exec_vols, steps))
            self.check_for_nan(x, y_hat)

            # we have to concatenate the data to have a meaningfull discriminator execution
            fake_trades = torch.cat((x, y_hat), dim=1)
            real_trades = torch.cat((x, y), dim=1)
            self.debug_print("fake_trades output:", fake_trades.shape)
            self.debug_print("real_trades output:", real_trades.shape)

            # disc output here
            disc_real = self.discriminator(real_trades[:, :, :-1]).reshape(-1)
            disc_fake = self.discriminator(fake_trades[:, :, :-1]).reshape(-1)
            self.check_for_nan(real_trades, disc_real)
            self.check_for_nan(fake_trades, disc_fake)

            # Gradient penalty
            gradient_penalty = self.__gradient_penalty(real_trades, fake_trades)
            # Adversarial loss
            d_loss = (
                -torch.mean(disc_real)
                + torch.mean(disc_fake)
                + self.lambda_gp * gradient_penalty
            )

            tqdm_dict = {"d_loss": d_loss}
            self.log("d_loss", d_loss, on_step=False, on_epoch=True, logger=True)

            output = OrderedDict({"loss": d_loss, "progress_bar": tqdm_dict})
            return output

    #### Validation and end of the epoch ####

    def validation_step(self, batch, batch_idx):
        """Define the validation step to check for results data"""
        (x, orderbooks, exec_vols), y = batch

        steps = 1
        # ---- autoregressive steps --- #
        # in this version of GAN we just use the next step
        # if self.curriculum_execution:# and self.current_epoch >= 35:
        #    steps = 1 #(self.current_epoch + 1) * 5 #
        # reduce the size of y to comply with the number of steps
        # for example we just take the next 2 future orders if steps=2
        y = y[:, :steps, :]

        y_hat = self((x, orderbooks, exec_vols, steps))
        return {"real_trade": y, "generated_trade": y_hat}

    def create_val_dataframe(
        self, real_trades: np.ndarray, generated_trades: np.ndarray
    ):
        """create a dataframe with real and fake trades, to dump
        and store results for each validation epoch
        """
        real = pd.DataFrame(real_trades)
        generated = pd.DataFrame(generated_trades)
        trades_df = pd.concat((real, generated), axis=1)
        trades_df.columns = ["real_" + c for c in self.all_features] + [
            "fake_" + c for c in self.all_features
        ]

        # Unnormalized all columns
        for col, scaler in self.rawloader.scalers.items():
            for fr in ["fake_", "real_"]:
                if fr + col in trades_df.columns:
                    trades_df[fr + col] = scaler.inverse_transform(
                        trades_df[fr + col].values.reshape(-1, 1)
                    ).astype(int)

        for col in ["SIZE_TYPE"]:
            fake_col = "fake_" + col
            trades_df[fake_col] = np.where(trades_df[fake_col] >= 0, 1, -1)

        # fix SIZE
        for col in ["real_", "fake_"]:
            trades_df[col + "SIZEorig"] = np.where(
                trades_df[col + "SIZE_TYPE"] == 1,
                trades_df[col + "SIZE"],
                trades_df[col + "SIZE100s"] * 100,
            )

        for col in ["spread"]:
            for fr in ["fake_", "real_"]:
                fr_col = fr + col
                trades_df[fr_col] = trades_df[fr_col].round()

        for col in ["BUY_SELL_FLAG"]:
            # "TYPE"]:
            fake_col = "fake_" + col
            trades_df[fake_col] = np.where(trades_df[fake_col] >= 0, 1, -1)

        for col in ["TYPE"]:
            fake_col = "fake_" + col
            trades_df[fake_col] = np.where(
                trades_df[fake_col] <= -0.33,
                -1,
                np.where(trades_df[fake_col] >= 0.33, 1, 0),
            )

        return trades_df

    def validation_epoch_end(self, outputs):
        in_real = []
        in_generated = []
        for x in outputs:
            in_real.append(x["real_trade"])
            in_generated.append(x["generated_trade"])

        # check if the reshape make sense or not here, but it should
        real = torch.cat(in_real, dim=1).reshape(-1, self.n_features)
        generated = torch.cat(in_generated, dim=1).reshape(-1, self.n_features)
        trades_df = self.create_val_dataframe(
            real.detach().cpu().numpy(), generated.detach().cpu().numpy()
        )

        # outputs directory
        epoch = str(self.current_epoch).zfill(3)
        current_outputs_dir = self.model_path + epoch
        os.makedirs(current_outputs_dir, exist_ok=True)

        # save on local dirs for now
        # save `csv` containing validation outputs
        trades_df.to_csv(current_outputs_dir + f"/results_{epoch}.csv")
        # save plots

        # plot general type
        os.makedirs(current_outputs_dir + "/type", exist_ok=True)
        self.__plot_results(
            trades_df,
            trades_df,
            epoch,
            datadir=current_outputs_dir + "/type",
            to_plot=[("real_TYPE", "fake_TYPE", "TYPE")],
        )
        self.__plot_corr_results(
            trades_df, trades_df, epoch, current_outputs_dir + "/type", ["TYPE"]
        )

        for type_id, type_str in [(-1, "del"), (0, "market"), (1, "add")]:
            real_tmp_df = trades_df[trades_df["real_TYPE"] == type_id]
            fake_tmp_df = trades_df[trades_df["fake_TYPE"] == type_id]

            os.makedirs(current_outputs_dir + "/" + type_str, exist_ok=True)
            os.makedirs(
                current_outputs_dir + "/" + type_str + "/corr_plots", exist_ok=True
            )
            wandb_plots = self.__plot_results(
                real_tmp_df,
                fake_tmp_df,
                epoch,
                datadir=current_outputs_dir + "/" + type_str,
            )
            self.__plot_corr_results(
                real_tmp_df,
                fake_tmp_df,
                epoch,
                datadir=current_outputs_dir + "/" + type_str + "/corr_plots",
                corr_features=[x for x in self.order_features if x != "TYPE"]
                + ["SIZEorig"],
            )

        self.__log_results_tb(trades_df, epoch)

    def __plot_corr_results(
        self,
        real_df: pd.DataFrame,
        fake_df: pd.DataFrame,
        epoch: str,
        datadir: str,
        corr_features: list,
    ):
        # generate and save distribution plot for each column
        images = []

        for col_i in corr_features:
            for col_j in self.featureset.state_features():
                if col_j == "midprice":
                    continue
                real_col_i, fake_col_i, col_i = (
                    "real_" + col_i,
                    "fake_" + col_i,
                    col_i,
                )
                real_col_j, fake_col_j, col_j = (
                    "real_" + col_j,
                    "fake_" + col_j,
                    col_j,
                )

                fig, axs = plt.subplots(1, 2)
                sns.histplot(
                    data=real_df,
                    x=real_col_i,
                    y=real_col_j,
                    bins=30,
                    color="b",
                    ax=axs[0],
                )
                axs[0].set_title("Real")
                sns.histplot(
                    data=fake_df,
                    x=fake_col_i,
                    y=fake_col_j,
                    bins=30,
                    color="orange",
                    ax=axs[1],
                )
                axs[1].set_title("Synthetic")
                plt.savefig(datadir + f"/corr_{(col_i, col_j)}.png")
                plt.clf()
                plt.close()

    def __plot_results(
        self,
        real_df: pd.DataFrame,
        fake_df: pd.DataFrame,
        epoch: str,
        datadir: str,
        to_plot: list = [],
    ):
        """Save distribution plots."""
        # generate and save distribution plot for each column
        images = []
        if len(to_plot) == 0:
            to_plot = [("real_" + col, "fake_" + col, col) for col in self.all_features]
            # add original size (it's not a feature)
            to_plot += [("real_SIZEorig", "fake_SIZEorig", "SIZEorig")]

        for real_col, fake_col, col in to_plot:
            fig = plt.figure()

            sns.histplot(data=real_df, x=real_col, label="Real", color="b", bins=50)
            sns.histplot(
                data=fake_df,
                x=fake_col,
                label="Fake",
                color="orange",
                alpha=0.3,
                bins=50,
            )
            plt.legend()
            plt.title(f"{col} epoch {epoch}")
            plt.xlabel(col)
            plt.savefig(datadir + f"/{col}.png")
            plt.clf()
            plt.close()

        return images

    def __log_results_tb(self, trades_df: pd.DataFrame, epoch: str):
        """Prepare distribution plots for tensorboard."""
        # generate and save distribution plot for each column
        tensorboard = self.logger.experiment
        for col in trades_df.columns:
            if int(epoch) > 0 and "real" in col:
                continue  # not need to store real trace after epoch 0
            tensorboard.add_histogram(col, trades_df[col].values, epoch)


def reproducibility(seed=42):
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"
    pl.seed_everything(seed, workers=True)
    # to disable if the input size change a lot at runtime
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure that all operations are deterministic on GPU (if used) for reproducibility
    torch.backends.cudnn.determinstic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def main(args: Namespace) -> None:
    # enable reproducibility (best effort)
    reproducibility()

    model = LOBGAN(**vars(args))
    tb_logger = TensorBoardLogger(args.log_dir, name=GAN_VERSION_NAME)

    epoch_checkpoint_callback = MyPeriodicCheckpoint(every=1)
    trainer = Trainer(
        max_epochs=args.epochs,
        gpus=args.gpus,
        callbacks=[
            epoch_checkpoint_callback,
        ],
        logger=tb_logger,
    )
    trainer.fit(model)


# 07, 08, 11, 15, 19,
if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--batch_size", type=int, default=64, help="size of the batches"
    )
    parser.add_argument(
        "--dates",
        type=str,
        default=None,
        action="append",
        help="the dates to execute",
        choices=[
            "20210119",
            "20210120",
            "20210111",
            "20210106",
            "20210115",
            "20210122",
            "20210104",
            "20210113",
            "20210108",
            "20210121",
            "20210112",
            "20210107",
            "20210105",
            "20210114",
        ],
    )
    parser.add_argument("--debug", default=False, action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--ticker",
        type=str,
        default="AVXL",
        help="the ticker to run",
        choices=config.AVAILABLE_TICKERS,
    )
    parser.add_argument(
        "--model_base_path",
        type=str,
        default=MODEL_BASE_PATH,
        help="where we store temporany datasets and we save models",
    )
    parser.add_argument(
        "--input_datadir",
        type=str,
        default=ROOT_PATH + INPUT_DATADIR,
        help="size of the batches",
    )
    parser.add_argument(
        "--log_dir", type=str, default=LOG_DIR, help="The directory where to put logs"
    )
    parser.add_argument(
        "--gpus", type=int, default=None, help="The amount of gpus to use (if any)"
    )
    parser.add_argument(
        "--epochs", type=int, default=60, help="The number of epochs to run"
    )
    parser.add_argument(
        "--lookback_window",
        type=int,
        default=5,
        help="the lenght of historical data to use in the generation",
    )
    parser.add_argument(
        "--featureset",
        type=gan_utils.featureset_enum,
        default="NEW_SET",
        help="the features to use",
        choices=[e.name for e in gan_utils.FeatureSet],
    )

    hparams = parser.parse_args()
    main(hparams)
