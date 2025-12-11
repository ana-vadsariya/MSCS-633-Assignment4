import matplotlib.pyplot as plt
import seaborn as sns

def plot_score_distribution(scores, labels, threshold):
    plt.figure(figsize=(10, 5))
    sns.histplot(scores[labels == 0], bins=100, label="Normal", stat="density")
    sns.histplot(scores[labels == 1], bins=100, label="Fraud", stat="density")
    plt.axvline(threshold, color="red", linestyle="--")
    plt.legend()
    plt.title("Anomaly Score Distribution")
    plt.show()
