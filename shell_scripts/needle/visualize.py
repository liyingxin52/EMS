import argparse
import os
import time

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import json
import glob

# method = "MyAlg"
# TAG="256_1024_70_100"
# MODEL_NAME = "Llama-2-7b-chat-hf"
# FOLDER_PATH = f"./results_needle/results/{MODEL_NAME}_{method}_{TAG}/"
# PRETRAINED_LEN=4096

def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default="full", choices=['FULL', 'Sink', 'H2O', 'SnapKV', 'MyAlg'])
    parser.add_argument('--model_name', type=str, default='Llama-2-7b-chat-hf', choices=[
        'Llama-2-7b-chat-hf', 'Meta-Llama-3-8B-Instruct', 'longchat-7b-v1.5-32k', 'Mistral-7B-Instruct-v0.2'])
    parser.add_argument('--tag', type=str, default='test')
    args = parser.parse_args()
    return args

def main():
    args = args_parser()

    method = args.method
    TAG = args.tag
    MODEL_NAME = args.model_name
    FOLDER_PATH = f"./results_needle/results/{MODEL_NAME}_{method}_{TAG}/"
    if MODEL_NAME == 'Llama-2-7b-chat-hf':
        PRETRAINED_LEN = 4096
    elif MODEL_NAME == 'Meta-Llama-3-8B-Instruct':
        PRETRAINED_LEN = 8192
    elif MODEL_NAME == 'longchat-7b-v1.5-32k':
        PRETRAINED_LEN = 32000
    elif MODEL_NAME == 'Mistral-7B-Instruct-v0.2':
        PRETRAINED_LEN = 32000
    else:
        print(f'Unsupported model_name {MODEL_NAME}')
        exit()

    # Path to the directory containing JSON results
    folder_path = FOLDER_PATH
    if("/" in folder_path):
        model_name = folder_path.split("/")[-2]
    else: model_name = MODEL_NAME
    print("model_name = %s" % model_name)

    # Using glob to find all json files in the directory
    json_files = glob.glob(f"{folder_path}*.json")
    # import ipdb; ipdb.set_trace()

    # List to hold the data
    data = []

    # Iterating through each file and extract the 3 columns we need
    for file in json_files:
        with open(file, 'r') as f:
            json_data = json.load(f)
            # Extracting the required fields
            
            try:
                document_depth = json_data.get("depth_percent", None)
                context_length = json_data.get("context_length", None)
            except:
                import pdb
                pdb.set_trace()
            # score = json_data.get("score", None)
            model_response = json_data.get("model_response", None).lower()
            needle = json_data.get("needle", None).lower()
            expected_answer = "eat a sandwich and sit in Dolores Park on a sunny day.".lower().split()
            score = len(set(model_response.split()).intersection(set(expected_answer))) / len(set(expected_answer))
            # Appending to the list
            data.append({
                "Document Depth": document_depth,
                "Context Length": context_length,
                "Score": score
            })

    # Creating a DataFrame
    df = pd.DataFrame(data)

    locations = list(df["Context Length"].unique())
    locations.sort()
    for li, l in enumerate(locations):
        if(l > PRETRAINED_LEN): break
    pretrained_len = li

    time_stamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))
    print(f'[{time_stamp}]')
    # print(df.head())
    print("Overall score %.3f" % df["Score"].mean())

    pivot_table = pd.pivot_table(df, values='Score', index=['Document Depth', 'Context Length'], aggfunc='mean').reset_index() # This will aggregate
    pivot_table = pivot_table.pivot(index="Document Depth", columns="Context Length", values="Score") # This will turn into a proper pivot

    # Create a custom colormap. Go to https://coolors.co/ and pick cool colors
    cmap = LinearSegmentedColormap.from_list("custom_cmap", ["#F0496E", "#EBB839", "#0CD79F"])

    # Create the heatmap with better aesthetics
    f = plt.figure(figsize=(10, 5))  # Can adjust these dimensions as needed
    heatmap = sns.heatmap(
        pivot_table,
        vmin=0, vmax=1,
        cmap=cmap,
        cbar_kws={'label': 'Score'},
        linewidths=0.5,  # Adjust the thickness of the grid lines here
        linecolor='grey',  # Set the color of the grid lines
        linestyle='--'
    )


    # More aesthetics
    model_name_ = MODEL_NAME
    plt.title(f'Pressure Testing {model_name_} \nFact Retrieval Across Context Lengths ("Needle In A HayStack")')  # Adds a title
    plt.xlabel('Token Limit')  # X-axis label
    plt.ylabel('Depth Percent')  # Y-axis label
    plt.xticks(rotation=45, fontsize=8)  # Rotates the x-axis labels to prevent overlap
    plt.yticks(rotation=0, fontsize=8)  # Ensures the y-axis labels are horizontal
    plt.tight_layout()  # Fits everything neatly into the figure area

    # Add a vertical line at the desired column index
    plt.axvline(x=pretrained_len + 0.8, color='white', linestyle='--', linewidth=4)

    model_name_str = model_name.split("_", 1)
    model_name = model_name_str[0]
    tag = model_name_str[1]
    os.makedirs(f"./results_needle/img/{model_name}", exist_ok=True)
    save_path = f"./results_needle/img/{model_name}/{tag}.png"
    print("saving at %s" % save_path)
    plt.savefig(save_path, dpi=150)
    print('')


if __name__ == "__main__":
    main()