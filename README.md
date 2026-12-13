# Unemployment Analysis with Python

Exploratory data analysis of unemployment rate data, focused on the impact of
Covid-19 and seasonal patterns, with insights that could inform economic and
social policy.

## Objectives
- Clean and explore unemployment rate data using Python
- Visualize unemployment trends over time
- Measure the impact of Covid-19 on unemployment
- Identify seasonal and regional patterns
- Present insights relevant to policy making

## Dataset
Unemployment in India (Kaggle), monthly state-wise data including
Estimated Unemployment Rate (%), Estimated Employed, and Labour Participation Rate (%).

## Tech Stack
Python, pandas, NumPy, Matplotlib, Seaborn, statsmodels

## Project Structure
unemployment-analysis/
├── data/                       # dataset
├── outputs/                    # generated charts
├── unemployment_analysis.py    # main analysis script
├── requirements.txt
└── README.md

## How to Run
1. Clone the repo
   git clone https://github.com/<your-username>/unemployment-analysis.git
2. Create and activate a virtual environment
   python -m venv venv
   venv\Scripts\activate
3. Install dependencies
   pip install -r requirements.txt
4. Run
   python unemployment_analysis.py

## Methodology
1. Data cleaning: standardized column names, parsed dates, removed duplicates and nulls
2. EDA: summary statistics, trend plots, state-wise comparison
3. Covid analysis: compared pre-Covid and Covid-period averages, state-level increase
4. Seasonality: monthly averages and state-month heatmap, time-series decomposition
5. Correlation analysis between unemployment, employment and labour participation

## Key Findings
- Unemployment rose sharply from X% pre-Covid to Y% during Covid
- Peak of Z% in April/May 2020 following the national lockdown
- Most affected states: ...
- Seasonal pattern: ...
- Urban areas vs rural areas: ...

## Policy Insights
- Targeted support (employment guarantee, cash transfers) for the worst-hit states
- Support for urban informal workers during lockdowns
- Plan seasonal job programs in months with typically higher unemployment
- Invest in skill development and recovery programs for sectors hit hardest

## Limitations
- Short time span limits conclusions about long-term seasonality
- Self-reported survey data may carry sampling bias

## Visualizations
![Overall trend](outputs/01_overall_trend.png)
![Covid comparison](outputs/02_covid_comparison.png)
![State impact](outputs/03_state_impact.png)

## Author
Sadiya Shakil Sayyad