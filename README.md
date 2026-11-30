Customer Segmentation with K-Means

This project applies unsupervised clustering to the Mall Customers dataset. It uses K-Means with k = 5 to group customers by age, annual income, and spending score, then labels each group with a business-friendly segment name. The elbow method justifies the choice of k, and joblib saves and reloads the model.

How to Run:

Place Mall_Customers.csv in the project folder, then run these commands:

pip install -r requirements.txt
python mall_clustering.py

The script prints the summaries, shows the plots, and saves the figures and model files to the project folder.

Results:

The elbow plot bends near k = 5, which supports five segments. Each segment is labeled from its average income and spending score:

Cluster 0: Low Income, Low Spenders. 20 customers, average age 46.2, income 26.8k, spending 18.4.
Cluster 1: Middle Income, High Spenders. 54 customers, average age 25.2, income 41.1k, spending 62.2.
Cluster 2: High Income, High Spenders. 40 customers, average age 32.9, income 86.1k, spending 81.5.
Cluster 3: High Income, Low Spenders. 39 customers, average age 39.9, income 86.1k, spending 19.4.
Cluster 4: Middle Income, Medium Spenders. 47 customers, average age 55.6, income 54.4k, spending 48.9.

Business Interpretation:

High Income, High Spenders are the most valuable customers, so loyalty programs and premium offers suit them. High Income, Low Spenders have the money to spend but don't shop at the mall, making them the clearest target for a marketing campaign. Middle Income, High Spenders are young and spend heavily, so trend-based promotions may work well. Middle Income, Medium Spenders are the oldest group with moderate spending, a good fit for seasonal offers. Low Income, Low Spenders are the smallest and least engaged group, best treated as a low-priority segment.

Plots:

elbow_plot_mall.png shows inertia against k.
segments_plot.png shows the segments by income versus spending and by age versus spending.

Requirements

Python 3.12, plus pandas, matplotlib, scikit-learn, and joblib.
