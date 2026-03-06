# Olympics_ML
Olympic Athletes Clustering Analysis

This project explores Olympic athletics results using unsupervised machine learning (K-Means clustering).
The goal is to identify different types of athletes based on performance, time period, nationality, and competition location.

Project Overview

The script processes Olympic race results and groups athletes into clusters that represent different performance patterns.
It focuses on the 100M Men event and analyzes how athletes can be grouped based on:

competition year

relative performance

nationality

competition location

The clustering helps reveal patterns between athletes, eras, and national dominance in sprinting events.

Technologies Used

Python

pandas

numpy

scikit-learn

matplotlib

Data Processing Pipeline
1. Data Loading

The dataset is loaded from:

results.csv

Rows with corrupted or invalid data are skipped automatically.

2. Result Conversion

Race results are converted to numerical values (seconds).
The script supports multiple formats:

SS

MM:SS

HH:MM:SS

Example:

Original Result	Converted Value
9.86	9.86
1:45	105
0:09:80	9.8
3. Data Cleaning

Rows with missing values in the following columns are removed:

Result

Year

Nationality

Location

4. Event Filtering

The dataset is filtered to analyze only:

100M Men
5. Performance Normalization

Results are standardized within the event to compute relative performance:

(Result - mean) / standard deviation

This allows comparison of athletes relative to their competition.

6. Feature Engineering

The following features are used for clustering:

Year

Relative result performance

Nationality (encoded)

Competition location (encoded)

Categorical variables are encoded using Label Encoding.

7. Feature Scaling

All features are standardized using StandardScaler to ensure equal contribution during clustering.

8. Clustering

The script uses K-Means clustering with:

3 clusters

random_state = 42

n_init = 10

Each athlete is assigned to a cluster representing a type of runner.

Visualization

The script generates a scatter plot showing:

X-axis: Year

Y-axis: Relative performance

Color: Athlete cluster type

This visualization highlights how athlete types evolve across different Olympic periods.

Cluster Interpretation

For each cluster, the script prints:

most common nationalities

average competition year

number of athletes

example athletes from the cluster

Example output:

--- TYPE 0 ---
Main nations: USA, JAM, CAN
Average period: around year 2008
Number of athletes: 120
Example athletes:
  * Athlete Name (100M Men, 2008) - Result: 9.85
