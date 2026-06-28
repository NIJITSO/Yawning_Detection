import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.titlesize': 16,
    'figure.dpi': 300
})

# Load the features csv to extract video names
features_csv = "extracted_features.csv"
if not os.path.exists(features_csv):
    raise FileNotFoundError(f"Error: {features_csv} not found.")

df = pd.read_csv(features_csv)
videos = df['video_name'].unique()

# Parse gender and action
parsed = []
for v in videos:
    parts = v.split('-')
    gender = 'Homme (Male)' if 'Male' in parts[1] else 'Femme (Female)' if 'Female' in parts[1] else 'Inconnu'
    
    # Classify actions (normalize Yawning, TalkingYawning, Talkingyawning)
    action_raw = parts[2].replace('.avi', '').lower()
    if 'yawning' in action_raw:
        action = 'Yawning (Bâillement)'
    elif 'talking' in action_raw:
        action = 'Talking (Parole)'
    else:
        action = 'Normal (Calme)'
        
    parsed.append({'Genre': gender, 'Classe d\'Action': action})

df_parsed = pd.DataFrame(parsed)

# Plot
plt.figure(figsize=(9, 6))
ax = sns.countplot(
    data=df_parsed,
    x='Classe d\'Action',
    hue='Genre',
    order=['Normal (Calme)', 'Talking (Parole)', 'Yawning (Bâillement)'],
    palette={'Homme (Male)': '#4C72B0', 'Femme (Female)': '#DD8452'},
    edgecolor="black",
    linewidth=0.8
)

plt.title("Répartition des vidéos du dataset YawDD (Configuration Mirror)", pad=20, weight='bold')
plt.xlabel("Classe d'Action", labelpad=10)
plt.ylabel("Nombre de Vidéos", labelpad=10)
plt.ylim(0, 70)

# Add counts on top of the bars
for p in ax.patches:
    height = p.get_height()
    if height > 0:
        ax.annotate(
            f'{int(height)}',
            (p.get_x() + p.get_width() / 2., height),
            ha='center', va='center',
            xytext=(0, 8),
            textcoords='offset points',
            fontsize=11,
            weight='bold'
        )

plt.legend(title="Genre", frameon=True, shadow=False)
plt.tight_layout()

# Save paths
workspace_path = r"c:\Users\BADR\Desktop\Yawning Detection\visualizations\0_yawdd_dataset_distribution.png"
artifact_path = r"C:\Users\BADR\.gemini\antigravity\brain\89e2a43c-45f8-4fcb-9098-18036b236f40\0_yawdd_dataset_distribution.png"

# Ensure directories exist
os.makedirs(os.path.dirname(workspace_path), exist_ok=True)
os.makedirs(os.path.dirname(artifact_path), exist_ok=True)

# Save
plt.savefig(workspace_path, dpi=300, bbox_inches='tight')
plt.savefig(artifact_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Plot saved successfully to:\n1. {workspace_path}\n2. {artifact_path}")
