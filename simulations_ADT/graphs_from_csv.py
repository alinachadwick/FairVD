import pandas as pd
import matplotlib.pyplot as plt
import os

output_dir = "output_adt"  # adjust if needed
input_dir = "output"

rules = ["Borda", "Copeland", "Sum", "Ranked Pairs", "Schulze"]
colors = ["blue", "red", "green", "orange", "brown"]

# Map variable names to the new x-axis labels
xlabels = {
    "m": "Number of Alternatives (m)",
    "k": "Number of Features (k)",    
    "n": "Number of Voters (n)"
}

case_names = ["AU", "HN", "AN", "HU"]  # adjust to match your CSVs

for case_name in case_names:
    for variable_name, xlabel in xlabels.items():
        csv_path = os.path.join(input_dir, f"kt_vs_{variable_name}_{case_name}.csv")
        if not os.path.exists(csv_path):
            continue

        df = pd.read_csv(csv_path)

        plt.figure()
        for rule, color in zip(rules, colors):
            if rule in df.columns:
                plt.plot(df[variable_name], df[rule], label=rule, color=color)

        plt.xlabel(xlabel)
        plt.ylabel("Average Kendall Tau Distance")
        plt.legend()
        plt.title(f"{case_name}: Kendall Tau Distance vs. {xlabel}")

        plt.savefig(os.path.join(output_dir, f"kt_vs_{variable_name}_{case_name}.png"))
        plt.savefig(os.path.join(output_dir, f"kt_vs_{variable_name}_{case_name}.pdf"),
                    format="pdf", bbox_inches="tight")
        plt.close()
        print(f"Saved: kt_vs_{variable_name}_{case_name}")