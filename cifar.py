import copy 
import random
import torch
import logging
import math 
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from models.resnet_cifar import ResNet
from pathlib import Path
from torch import nn
from pgd_moc import mocreg_training, compute_moc
from utils import compute_adv_values, get_args, visualize_adv_examples, export_robustness_curve,export_adv_examples, export_adv_examples_tikz, visualize_robustness_curve, export_metric_table, export_moc_curve
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms


args = get_args()
seed = args.seed
epsilon_tr = args.epsilon_tr
epsilon_te = args.epsilon_te
starting_epsilon_tr = args.starting_epsilon_tr
num_epochs = args.num_epochs
nbins_tr = args.nbins_tr
nbins_te = args.nbins_te
learning_rate = args.learning_rate
dy = args.dy
dx = args.dx
clipping_f = args.clipping_f
batch_size = args.batch_size
momentum = args.momentum


assert epsilon_te>= epsilon_tr
if nbins_tr==1:
    starting_epsilon_tr=epsilon_tr
assert nbins_te>1


random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed) 
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.manual_seed_all(seed)
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    torch.mps.manual_seed(seed)
else:
    device = torch.device("cpu")

print("Device:", device)
num_workers = 2 if device.type == "cuda" else 0
pin_memory = device.type == "cuda"

####START SCRIPT SPECIFIC 
more_general_mocreg = False  #never used 
criterion = nn.CrossEntropyLoss()

dataset_name = "cifar"

#adj based on loss and metric
moc_constants = {"L1": 1, "L2": math.sqrt(2),"Linf": 2}
try:
    moc_constant = moc_constants[args.dy_string]
except KeyError:
    raise ValueError(f"Unsupported metric: {args.dy_string}")
####END SCRIPT SPECIFIC 



base_path = Path("data")
save_path = base_path / dataset_name
save_path.mkdir(parents=True, exist_ok=True)
folder_ext=  dataset_name+ str(batch_size)+ "_" + dx + "_"+ dy.__name__+"_"+str(nbins_tr)

#maybe add a log txt file that includes all input parameters...
folder_path = Path("experiments") / folder_ext
folder_path.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=folder_path / "log.txt",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    filemode="w"
)

logger = logging.getLogger(__name__)


#grid for train
epsilon_tr_grid = np.linspace(starting_epsilon_tr, epsilon_tr, nbins_tr)

#grid for test
epsilon_te_grid = np.linspace(epsilon_tr, epsilon_te, nbins_te)

epsilon_union_grid = epsilon_te_grid

training_modes = {
    "vanilla": {"lambda_c": 0, "a": 0},
    "adv":     {"lambda_c": 0, "a": epsilon_tr},
    "mocreg":  {"lambda_c": moc_constant, "a": epsilon_tr if more_general_mocreg else 0},
}

hist_train = {mode: {} for mode in training_modes}
hist_test = {mode: {} for mode in training_modes}
hist_moc_union = {mode: {} for mode in training_modes}


robustness_gap = {mode: [] for mode in training_modes}
generalization_gap = {mode: [] for mode in training_modes}

hist_visualization_tr = {mode: {} for mode in training_modes}
hist_visualization_te = {mode: {} for mode in training_modes}


####START SCRIPT SPECIFIC 
test_transform = transforms.Compose([transforms.ToTensor()]) 
train_transform = test_transform

# train_transform = transforms.Compose([  #to not mix input distr when computing genGAP
#     transforms.RandomCrop(32, padding=4),
#     transforms.RandomHorizontalFlip(),
#     transforms.ToTensor()
# ])

train_dataset = datasets.CIFAR10(root=str(save_path), train=True, download=True, transform=test_transform)
test_dataset = datasets.CIFAR10(root=str(save_path), train=False, download=True, transform=test_transform)
union_dataset = ConcatDataset([train_dataset, test_dataset])


train_loader =  DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=num_workers,  pin_memory=pin_memory, persistent_workers=num_workers > 0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers,  pin_memory=pin_memory, persistent_workers=num_workers > 0)
union_loader = DataLoader(union_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers,  pin_memory=pin_memory, persistent_workers=num_workers > 0)




#!!!! we are generating now adversarial examples from each model, so we compare within each model, however we might also compare common adversarial examples (from vanilla)
#i.e. generate perturbations against one model (vanilla) and evaluate both models on such same adversarial input.


#for each (training) mode, we investigate the (tightness) of the bound: clean_loss-adv_loss(t) \leq lambda_c * moc(t)
#this is done on the common point t= epsilon_tr, and for a fair comparison nbins = 1  (i.e. mocreg operates on a single site just like adv training)

base_model = ResNet().to(device)
initial_model_path = folder_path / "initial_model.pt"
if initial_model_path.exists():
    base_model.load_state_dict(
        torch.load(
            initial_model_path,
            map_location=device,
            weights_only=True
        )
    )
else:
    torch.save(
        base_model.state_dict(),
        initial_model_path
    )
####END SCRIPT SPECIFIC 

for mode, params in training_modes.items():
    print(f"mode: {mode}")
    logger.info(f"mode: {mode}")

    lambda_c = params["lambda_c"]
    a = params["a"]

    model = copy.deepcopy(base_model)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)

    checkpoint_path = folder_path / f"checkpoint_{mode}.pt"

    start_epoch = 0

    if checkpoint_path.exists():

        print(f"Resuming {mode} from checkpoint...")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"] + 1

        print(f"Resuming from epoch {start_epoch + 1}")
        torch.set_rng_state(checkpoint["torch_rng"])

        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])

    for epoch in range(start_epoch, num_epochs):

        # if nbins_tr>1 and mode=="adv":
        #     #perform adv training subsequently (nbins_tr times)

        #     for t in epsilon_tr_grid:
        #         a = t
        #         epoch_loss, total_samples = mocreg_training(model, train_loader, epsilon_tr_grid, lambda_c, a, optimizer, criterion, dx, dy, learning_rate, clipping_f, device)


        # else:
        #     epoch_loss, total_samples = mocreg_training(model, train_loader, epsilon_tr_grid, lambda_c, a, optimizer, criterion, dx, dy, learning_rate, clipping_f, device)

        #for the other modes (vanilla -> no sense to train further, mocreg-> already performs training on the whole epsilon_tr_grid) 
        #notice that epsilon_tr_grid will only be used whenever lambda_c \neq 0
        epoch_loss, total_samples = mocreg_training(model, train_loader, epsilon_tr_grid, lambda_c, a, optimizer, criterion, dx, dy, learning_rate, clipping_f, device)
        
        print(f"Epoch {epoch+1}, Loss: {epoch_loss/total_samples:.4f}")
        logger.info(f"Epoch {epoch+1}, Loss: {epoch_loss/total_samples:.4f}")

        checkpoint_path = folder_path / f"checkpoint_{mode}.pt"

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": epoch_loss,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),

        }, checkpoint_path)
    
    #all training quantities are computed after (last) training (and at the end of all epochs), at the common reference value for adv training: epsilon_tr
    #all loss are avgs over whole reference set (either train or test), not an avg of the avg value coming from mini batch 
    

    
    clean_loss_tr, clean_accuracy_tr, _, _, _, _  = compute_adv_values(model, train_loader, 0, criterion, dx, learning_rate, clipping_f, device) 
    adv_loss_tr, adv_accuracy_tr,_, _, _, _ = compute_adv_values(model, train_loader, epsilon_tr, criterion, dx, learning_rate, clipping_f, device) 

    print(f"clean_loss_tr: {clean_loss_tr}")
    print(f"adv_loss_tr (at {epsilon_tr}) : {adv_loss_tr}")
    logger.info(f"clean_loss_tr: {clean_loss_tr}")
    logger.info(f"adv_loss_tr (at {epsilon_tr}) : {adv_loss_tr}")



    #compute the moc of trained network at single site epsilon_tr
    #moc, _ = compute_moc([epsilon_tr], model, train_loader, dx, dy,learning_rate, clipping_f, device)

    hist_train[mode]["clean_loss"] = clean_loss_tr
    hist_train[mode]["clean_accuracy"] = clean_accuracy_tr
    hist_train[mode]["adv_loss"] = adv_loss_tr
    hist_train[mode]["adv_accuracy"] = adv_accuracy_tr
    #hist_train[mode]["moc_t_value"] = epsilon_tr #will always be epsilon_tr 

    clean_loss_te, clean_accuracy_te, _,_,_,_ = compute_adv_values(model, test_loader, 0, criterion, dx, learning_rate, clipping_f, device) #they do not change if we retrain the model on multiple subsequent perturbation (for adv training) (models are fixed after training...)
    print(f"clean_loss_te: {clean_loss_te}")
    logger.info(f"clean_loss_te: {clean_loss_te}")
    print(f"clean_accuracy_te: {clean_accuracy_te}")
    logger.info(f"clean_accuracy_te: {clean_accuracy_te}")

    for t in epsilon_te_grid:
        hist_test[mode][t] = {}

        adv_loss_te, adv_accuracy_te, clean_examples_te, adv_examples_te, true_labels_te, predicted_labels_te = compute_adv_values(model, test_loader, t, criterion, dx, learning_rate, clipping_f, device) 
        #moc, _ = compute_moc([t], model, test_loader, dx, dy, learning_rate, clipping_f, device)  #shall be more efficient to use the whole epsilon_te_grid??

       
        hist_test[mode][t]["clean_loss"] = clean_loss_te
        hist_test[mode][t]["clean_accuracy"] = clean_accuracy_te
        hist_test[mode][t]["adv_loss"] = adv_loss_te
        hist_test[mode][t]["adv_accuracy"] = adv_accuracy_te
        #hist_test[mode][t]["moc_value"] = moc[0] #check if moc computation returns two values (0, and moc(t)) or just moc(t), adjust this accordingly to return moc(t)
        #hist_test[mode][t]["moc_t_value"] = t 

        if t == epsilon_te: #last grid value

            hist_visualization_te[mode]["clean"] = clean_examples_te
            hist_visualization_te[mode]["adv"] = adv_examples_te
            hist_visualization_te[mode]["true_labels"] = true_labels_te
            hist_visualization_te[mode]["predicted_labels"] = predicted_labels_te

    logger.info(f"adv_loss_te (at {epsilon_te_grid[0]}): {hist_test[mode][epsilon_te_grid[0]]['adv_loss'] }")

    moc, _ = compute_moc(epsilon_union_grid, model, union_loader, dx, dy, learning_rate, clipping_f, device)

    hist_moc_union[mode]=moc

    #quantities we might want to compute:
    robustness_gap[mode] = [hist_test[mode][epsilon_tr]["adv_loss"]-hist_train[mode]["adv_loss"]] #ROBUSTNESS GAP at t, (generalizes the Generalization GAP) (these shall be the same as in the epsilon_tr_grid.... so we evaluate at the common point epsilon_tr)
    generalization_gap[mode] = [clean_loss_te-hist_train[mode]["clean_loss"]] #GENERALIZATION GAP (i.e. ROBUSTNESS GAP at t=0) always avg loss (cumulative of train would tend to be greater than cumulative test loss)

    #notice that clean_loss_te and clean_loss_tr (similarly for clean_accuracy_tr and clean_accuracy_te) are the same for every t value in epsilon_te_grid (and epsilon_tr_grid)
    #as tr are computed on training set after (last) training

    #on training: advloss(t) - clean loss <= moc_c * moc(t)


#visualize_adv_examples(hist_visualization_tr, f"training set, epsilon={epsilon_tr}") 
#visualize_adv_examples(hist_visualization_te, f"test set, epsilon={epsilon_te}") 
export_adv_examples(hist_visualization_te, folder_path/f"test_figures_{str(epsilon_te)}")
export_adv_examples_tikz(hist_visualization_te, descr=f"Adversarial examples under dx {dx} and dy {args.dy_string} at {str(epsilon_te)}", image_dir=folder_path/f"test_figures_{str(epsilon_te)}")

#compute_metric_table()export_metric_table(hist_train, hist_test, epsilon_te_grid, robustness_gap, generalization_gap, output_dir):
#export this on disk, and generate related tikz file...


#compute accuracy under robustness curve using hist_test, and plot accuracy at epsilon across models
#visualize_robustness_curve(hist_test, epsilon_te_grid, "test set")
export_robustness_curve(hist_test, epsilon_te_grid, f"test set under dx {dx} and dy {args.dy_string}", folder_path)
export_metric_table(hist_train, hist_test, epsilon_tr_grid, epsilon_te_grid, robustness_gap, generalization_gap, f"under dx {dx} and dy {args.dy_string}", folder_path)

logger.info(f"Dataset: {dataset_name}")
logger.info(f"Device: {device}")
logger.info(f"Training modes: {training_modes}")
logger.info(f"MOC constant: {moc_constant}")

for arg, value in vars(args).items():
    logger.info(f"{arg}: {value}")

logger.info(f"dy_string: {args.dy_string}")
logger.info(f"starting_epsilon_tr: {starting_epsilon_tr}")
logger.info(f"criterion: {criterion}")
logger.info(f"epsilon_tr_grid: {epsilon_tr_grid}")
logger.info(f"epsilon_te_grid: {epsilon_te_grid}")
logger.info(f"epsilon_union_grid: {epsilon_union_grid}")
logger.info(f"trainTransform: {train_transform}")
logger.info(f"testTransform: {test_transform}")

logger.info("TRAIN LOADER CONFIGURATION:")
logger.info(f"Dataset: {type(train_loader.dataset).__name__}")
logger.info(f"Batch size: {train_loader.batch_size}")
logger.info(f"Shuffle: {train_loader.sampler.__class__.__name__}")
logger.info(f"Drop last: {train_loader.drop_last}")
logger.info(f"Number of workers: {train_loader.num_workers}")
logger.info(f"Pin memory: {train_loader.pin_memory}")

logger.info("TEST LOADER CONFIGURATION:")
logger.info(f"Dataset: {type(test_loader.dataset).__name__}")
logger.info(f"Batch size: {test_loader.batch_size}")
logger.info(f"Sampler: {test_loader.sampler.__class__.__name__}")
logger.info(f"Drop last: {test_loader.drop_last}")
logger.info(f"Number of workers: {test_loader.num_workers}")
logger.info(f"Pin memory: {test_loader.pin_memory}")

logger.info("UNION LOADER CONFIGURATION:")
logger.info(f"Dataset: {type(union_loader.dataset).__name__}")
logger.info(f"Batch size: {union_loader.batch_size}")
logger.info(f"Sampler: {union_loader.sampler.__class__.__name__}")
logger.info(f"Drop last: {union_loader.drop_last}")
logger.info(f"Number of workers: {union_loader.num_workers}")
logger.info(f"Pin memory: {union_loader.pin_memory}")


#visualize moc on the full dataset (train union test)
export_moc_curve(hist_moc_union, epsilon_union_grid, f"union set under dx {dx} and dy {args.dy_string}", folder_path) #alt, compute on union set...



