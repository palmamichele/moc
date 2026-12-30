import numpy as np 
import torch 
import os 
import argparse
import matplotlib.pyplot as plt 
import pandas as pd 
from pgd_moc import pgd_m, per_example, l2_distance, linf_distance, l1_distance
from torchvision.utils import save_image
from pathlib import Path


def get_args():
    parser = argparse.ArgumentParser(description="configuration")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon_tr", type=float, default=0.1)
    parser.add_argument("--epsilon_te", type=float, default=0.5)
    parser.add_argument("--starting_epsilon_tr", type=float, default=0.01)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--nbins_tr", type=int, default=1, help="Number of sites in the epsilon_tr grid")
    parser.add_argument("--nbins_te", type=int, default=10, help="Number of sites in the epsilon_te grid")
    parser.add_argument("--learning_rate", type=float, default=0.05, help="Step size of GD for the network ")
    parser.add_argument("--step_size_pgd", type=float, default=0.05, help="Step size of PGD")
    parser.add_argument("--dy", type=str, default="Linf", help="Metric for MOC computation (output space)")
    parser.add_argument("--dx", type=str, default="Linf", help="Metric used in MOC and adversarial training (input space)")
    parser.add_argument("--clipping_f", type=str, default="box_clipping", help="either None or box_clipping")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--momentum", type=float, default=0.0)

    args = parser.parse_args()

    args.dy_string = args.dy 

    if args.dy == "Linf":
        args.dy = linf_distance
    elif args.dy == "L2":
        args.dy = l2_distance
    elif args.dy == "L1":
        args.dy = l1_distance
    else:
        parser.error(f"dy '{args.dy}' currently not implemented")

    if args.clipping_f=="None":
        args.clipping_f=None
    elif args.clipping_f=="box_clipping":
        args.clipping_f=box_clipping
    else:
        parser.error(f"clipping_f '{args.clipping_f}' currently not implemented")

    return args


def box_clipping(x):
    #for MNIST in [0,1]^n
    a=0
    b=1
    return torch.clamp(x, a,b)


def compute_adv_values(model, loader, epsilon, criterion, dx, step_size_pgd, clipping_f, device, num_visualize=1):
    #returns in eval mode, the adversarial loss, and total number of samples seen via loader, for given perturbation budget epsilon
    #additionally it returns (some) adversarial examples and related predicted labels, and the corresponding clean version 

    was_training = model.training   #remember the caller's mode
    model.eval()                    #dropout off, BatchNorm uses running stats

    #returns avg adversarial loss and the accuracy across the entire loader 
    total_loss=0
    total_samples = 0
    total_acc=0

    clean_examples = []
    adv_examples = []
    example_labels = []
    adv_predictions = []


    for xb,yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        #generate adv examples via pgd with budget t  (according to loss_f)
        _, deltas = pgd_m(epsilon,model,xb,yb,dx, per_example(criterion),step_size_pgd*epsilon, clipping_f)
        
        adv_inputs = xb + deltas

        with torch.no_grad():
            adv_outputs = model(adv_inputs) #logits for a classifier
            preds = adv_outputs.argmax(dim=1)
            adv_loss = criterion(adv_outputs, yb)

        total_acc += (preds == yb).sum().item()
        total_loss += adv_loss.item()* xb.size(0)
        total_samples += xb.size(0)

        remaining = num_visualize - len(clean_examples)
        if remaining > 0:
            
            n = min(remaining, xb.size(0))

            clean_examples.extend(xb[:n].detach().cpu())
            adv_examples.extend(adv_inputs[:n].detach().cpu())
            example_labels.extend(yb[:n].detach().cpu().tolist())
            adv_predictions.extend(preds[:n].detach().cpu().tolist())

    model.train(was_training)
    return total_loss/total_samples, total_acc/total_samples, clean_examples, adv_examples, example_labels, adv_predictions


def compute_robustness_auc(hist, epsilon_grid):
    #given a grid with T sites (attack budgets), and resulting adversarial accuracy per site, computes area under Robustness curve.
    #for each respective training mode 

    training_modes = list(hist.keys())
    hist_auc = {mode: {} for mode in training_modes}

    for mode in training_modes:
        adv_accuracies_per_eps = np.array([hist[mode][t]["adv_accuracy"] for t in epsilon_grid]) #makes sure the ordering matches the one of epsilon_grid
        auc = np.trapezoid(adv_accuracies_per_eps, x=epsilon_grid)
        hist_auc[mode]=float(auc)
    
    #normalized_auc = auc / (epsilons[-1] - epsilons[0])
    return hist_auc


def visualize_adv_examples(hist, descr):
    #clean examples are the same for all training modes

    training_modes = list(hist.keys())
    clean = hist[training_modes[0]]["clean"] #clean are the same for all training modes
    labels = hist[training_modes[0]]["true_labels"]
    n = len(clean)

    fig, axes = plt.subplots(n, len(training_modes)+1, squeeze=False)
    axes[0, 0].set_title(f"Original {labels[0]}", fontsize=12, fontweight="bold")

    for j, mode in enumerate(training_modes):
        temp_lbl = hist[mode]["predicted_labels"][0]
        axes[0, j+1].set_title(f"adv example {mode} {temp_lbl}", fontsize=12, fontweight="bold")

    for i in range(n):
        x_clean = clean[i]

        if x_clean.shape[0] == 1:
            x_clean = x_clean.squeeze(0)
            cmap = "gray"
        else:
            x_clean = x_clean.permute(1, 2, 0)
            cmap = None

        axes[i,0].imshow(x_clean, cmap=cmap)
        if i!=0:
            axes[i,0].set_title(f"{labels[i]}")

        axes[i,0].axis("off")

        for j, mode in enumerate(training_modes):
            x_adv = hist[mode]["adv"][i]
            pred = hist[mode]["predicted_labels"][i]
        

            if x_adv.shape[0] == 1:
                x_adv = x_adv.squeeze(0)
            else:
                x_adv = x_adv.permute(1, 2, 0)


            axes[i, j+1].imshow(x_adv, cmap=cmap)

            if i!=0:
                axes[i, j+1].set_title(f"{pred}")

            axes[i,j+1].axis("off")


    fig.suptitle(descr, fontsize=14)
    plt.tight_layout()
    plt.show()



def export_adv_examples(hist, output_dir):
    #exports for tikz related to visualize_adv_examples plot
    #figures/clean_i.png, [mode]_i.png  (where [mode] is the value in training_modes)

    #clean_i.png is the original observation 
    #[mode]_i.png is the resulting adversarial example for clean_i.png, coming from the specific model (training mode)

    os.makedirs(output_dir, exist_ok=True)
    training_modes = list(hist.keys())
    clean = hist[training_modes[0]]["clean"] #clean are the same for all training modes
    true_labels = hist[training_modes[0]]["true_labels"]

    def to_list(x):
        # plain ints from tensors / numpy arrays / lists
        return [v.item() if hasattr(v, "item") else v for v in x]
    
    #labels = hist[training_modes[0]]["true_labels"]
    lbls = {"true": to_list(true_labels)}

    for i, img in enumerate(clean):
            save_image(img, f"{output_dir}/clean_{i}.png")

    for mode in training_modes:
        lbls[mode] = to_list(hist[mode]["predicted_labels"])

        for i, img in enumerate(hist[mode]["adv"]):
            save_image(img,f"{output_dir}/{mode}_{i}.png")

    #df has row with index of obs (i) and true label (i.e. label of clean) and predicted labels for each training mode
    df = pd.DataFrame.from_dict(lbls)
    df.index.name="obs"
    df.to_csv(os.path.join(output_dir, "labels.csv"))
   

def export_adv_examples_tikz(hist, descr="Adversarial examples",image_dir="figures", image_width="2cm",row_spacing="2.8cm", col_spacing="2.7cm"):
    #the .tex  will be placed inside the image_dir folder...
    title_y = "-0.5cm"
    training_modes = list(hist.keys())
    clean = hist[training_modes[0]]["clean"]
    true_labels = hist[training_modes[0]]["true_labels"]
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    output_file = image_dir / "adv_grid.tex"

    n = len(clean)

    def to_list(x):
        return [v.item() if hasattr(v, "item") else v for v in x]

    true_labels = to_list(true_labels)

    predicted_labels = {mode: to_list(hist[mode]["predicted_labels"]) for mode in training_modes}

    def latex_escape(s):
        replacements = {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }
        return "".join(replacements.get(c, c) for c in str(s))

    lines = []
    lines.append(r"\begin{figure}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\begin{tikzpicture}")
    lines.append(r"\tikzset{img/.style={inner sep=0pt, outer sep=0pt}}")



    lines.append(rf"\node[font=\bfseries\small] at (0,{title_y}) {{original}};")



    for j, mode in enumerate(training_modes):
        x = f"{j+1}*{col_spacing}"
        lines.append(
            rf"\node[font=\bfseries\small] at ({x}, {title_y}) "
            rf"{{{latex_escape(mode)}}};"
        )

    for i in range(n):

        y = f"-{i+1}*{row_spacing}"

        clean_path = image_dir/f"clean_{i}.png"

        lines.append(
            rf"\node[img,anchor=north] at (0,{y}) "
            rf"{{\includegraphics[width={image_width}]"
            rf"{{{clean_path}}}}};"
        )

        lines.append(
            rf"\node[font=\small] at (0,{y}-2.15cm) "
            rf"{{True: {latex_escape(true_labels[i])}}};"
        )

        for j, mode in enumerate(training_modes):

            x = f"{j+1}*{col_spacing}"

            adv_path = image_dir/f"{mode}_{i}.png"
            pred = predicted_labels[mode][i]

            lines.append(
                rf"\node[img,anchor=north] at ({x},{y}) "
                rf"{{\includegraphics[width={image_width}]"
                rf"{{{adv_path}}}}};"
            )

            # Predicted label
            lines.append(
                rf"\node[font=\small] at ({x},{y}-2.15cm) "
                rf"{{Pred: {latex_escape(pred)}}};"
            )

    lines.append(r"\end{tikzpicture}")

    lines.append(rf"\caption{{{latex_escape(descr)}}}")
    lines.append(r"\label{fig:adv_examples}")
    lines.append(r"\end{figure}")



    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"TikZ figure exported to: {output_file}")




def visualize_robustness_curve(hist, epsilon_grid, descr):
    plt.figure(figsize=(8, 5))
    training_modes = list(hist.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(training_modes)))
    

    for mode, color in zip(training_modes, colors):
        adv_accuracies_per_eps = np.array([hist[mode][t]["adv_accuracy"] for t in epsilon_grid]) #makes sure the ordering matches the one of epsilon_te_grid

        plt.plot(epsilon_grid,adv_accuracies_per_eps,color=color,marker="o",linestyle="-",label=f"{mode}")


    plt.xlabel(r"Perturbation budget")
    plt.ylabel("Adversarial accuracy")
    plt.title(f"Robustness curves {descr}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    plt.close()





def export_robustness_curve(hist, epsilon_grid, descr, output_dir):
    training_modes = list(hist.keys())
    data = {"epsilon": epsilon_grid}
    for mode in training_modes:
        adv_accuracies = np.array([
            hist[mode][t]["adv_accuracy"] for t in epsilon_grid
        ])

        data[mode] = adv_accuracies

    df = pd.DataFrame(data)

  
    csv_path = output_dir / "robustness_curve.csv"
    df.to_csv(csv_path, index=False)

    hist_auc = compute_robustness_auc(hist, epsilon_grid)

    add_auc_descr = " ".join(f"AUC for {mode} is {hist_auc[mode]}" for mode in training_modes)

    color_palette = [
        "blue",
        "red",
        "green!60!black",
        "orange",
        "violet",
        "cyan!70!black",
        "black",
        "magenta"
    ]

    colors = {
        mode: color_palette[i % len(color_palette)]
        for i, mode in enumerate(training_modes)
    }

    tex_path = output_dir / "robustness_curve.tex"

    

    with open(tex_path, "w") as f:

        f.write(r"""
        \begin{figure}[ht]
            \centering
            \begin{tikzpicture}
            \begin{axis}[
                width=12cm,
                height=7cm,
                xlabel={Perturbation budget},
                ylabel={Adversarial accuracy},
                grid=major,
                legend pos=south west,
                ymin=0,
                ymax=1,
            ]
        """)

        for mode in training_modes:

            color = colors[mode]

            f.write(r"""
                \addplot[
                    color=""" + color + r""",
                    mark=*,
                    solid,
                    thick
                ]
                table[
                    x=epsilon,
                    y=""" + mode + r""",
                    col sep=comma
                ] {""" + f"{csv_path}" + r"""};

                \addlegendentry{""" + mode + r"""}
            """)

        f.write(r"""
            \end{axis}
            \end{tikzpicture}

            \caption{Robustness curves """ + descr +" "+add_auc_descr+ r""".}
            \label{fig:robustness_""" + descr.replace(" ", "_") + r"""}

        \end{figure}
        """)

    print(f"CSV exported to: {csv_path}")
    print(f"LaTeX exported to: {tex_path}")




def export_moc_curve(hist_moc_union, epsilon_union_grid, descr, output_dir):

    training_modes = list(hist_moc_union.keys())
    data = {"epsilon": epsilon_union_grid}

    for mode in training_modes:
        moc_values = np.array(hist_moc_union[mode])
        data[mode] = moc_values

    df = pd.DataFrame(data)

    csv_path = output_dir / "moc_curve.csv"
    df.to_csv(csv_path, index=False)

    color_palette = [
        "blue",
        "red",
        "green!60!black",
        "orange",
        "violet",
        "cyan!70!black",
        "black",
        "magenta"
    ]

    colors = {
        mode: color_palette[i % len(color_palette)]
        for i, mode in enumerate(training_modes)
    }


    tex_path = output_dir / "moc_curve.tex"

    with open(tex_path, "w") as f:

        f.write(r"""
        \begin{figure}[ht]
            \centering
            \begin{tikzpicture}
            \begin{axis}[
                width=12cm,
                height=7cm,
                xlabel={Perturbation budget},
                ylabel={MOC},
                grid=major,
                legend pos=south west,
            ]
        """)

        for mode in training_modes:

            color = colors[mode]

            f.write(r"""
                \addplot[
                    color=""" + color + r""",
                    mark=*,
                    solid,
                    thick
                ]
                table[
                    x=epsilon,
                    y=""" + mode + r""",
                    col sep=comma
                ] {""" + f"{csv_path}" + r"""};

                \addlegendentry{""" + mode + r"""}
            """)

        f.write(r"""
            \end{axis}
            \end{tikzpicture}

            \caption{MOC curves """ + descr + r""".}
            \label{fig:moc_""" + descr.replace(" ", "_") + r"""}

        \end{figure}
        """)

    print(f"CSV exported to: {csv_path}")
    print(f"LaTeX exported to: {tex_path}")



def export_metric_table(hist_train, hist_test, epsilon_tr_grid, epsilon_te_grid, robustness_gap, generalization_gap, descr, output_dir):
    training_modes = list(hist_train.keys())
    df_train = pd.DataFrame.from_dict(hist_train, orient="index")
    df_train.index.name = "training_mode"


    metrics = {}

    for mode in training_modes:
        metrics[mode] = {
            "Robustness gap": round(robustness_gap[mode][0], 4), #this is computed at epsilon_tr
            "Generalization gap": round(generalization_gap[mode][0], 4), 
            "Clean accuracy (train)":  round(hist_train[mode]["clean_accuracy"], 4) , 
            "Clean accuracy (test)": round(hist_test[mode][epsilon_te_grid[0]]["clean_accuracy"], 4), #same for all t
        }
        

    df = pd.DataFrame(metrics)
    latex_table = df.to_latex(
    float_format="%.4f",
    caption=f"epsilon tr is {epsilon_tr_grid[-1]}, epsilon te is {epsilon_te_grid[-1]} {descr} ",
    label=f"tab:metrics",
    bold_rows=False,
    escape=True
    )

    filename = f"metrics_.tex"
    with open(os.path.join(output_dir, filename), "w") as f:
        f.write(latex_table)
