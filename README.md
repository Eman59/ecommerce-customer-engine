# Project: E-Commerce-Customer-Segmentation-Project

## Description

Analysis of an `E-Commerce customer database` that lists purchases made by over 4000 customers over a period of one year, I developed a model that allows to anticipate the purchases that will be made by a `new customer`, during the following year, from its first purchase.

## Business Use-case Overview
`Customer segmentation` is the practice of dividing a customer base into groups of individuals that are similar in specific ways relevant to `marketing`, such as `age`, `gender`, `interests` and `spending habits`. and also be seen as the practice of dividing a `company’s customers` into groups that reflect similarity among customers in each group. The goal of segmenting customers is to decide how to relate to customers in each segment in order to maximize the value of each customer to the business

Companies employing customer segmentation operate under the fact that every customer is different and that their `marketing efforts` would be better served if they `target specific`, `smaller groups` with messages that those costomers would find relevant and lead them to buy something. Companies also hope to gain a `deeper understanding` of their `customers' preferences` and needs with the idea of discovering what each segment finds most valuable to more accurately `tailor marketing materials` toward that segment.

Customer segmentation relies on identifying key differentiators that divide customers into groups that can be targeted. Information such as a customers' demographics (age, race, religion, gender, family size, ethnicity, income, education level), geography (where they live and work), psychographic (social class, lifestyle and personality characteristics) and behavioral (spending, consumption, usage and desired benefits) tendencies are taken into account when determining customer segmentation practices.


## Install
This project requires Python 3.7 and the following Python libraries installed:

* Numpy
* Pandas
* matplotlib
* scikit-learn

You will also need to have the software installed to run and execute a Jupyter Notebook

If you do not have Python installed yet, it is highly recommended that you install the `Anaconda distribution` of Python, which already has the above packages and more included. Make sure that you select the Python 3.7 installer and not the Python 2.x installer.


## Data
The customer segments data is included as a selection of app. 4000 data points collected on data found from an E-Commerce database, which was gotton from UCI Machine Learning Repository. You use this data in your local machine, you have to clone and unzip the `data.csv` file from this Repo.  

### Features
This dataframe contains 8 variables that correspond to:

1. **InvoiceNo**:  Invoice number. `Nominal`, a `6-digit integral` number uniquely assigned to each transaction. If this code starts with letter `'c'`, it indicates a cancellation.
2. **StockCode**: Product (item) code. `Nominal`, a `5-digit integral` number uniquely assigned to each distinct product.
3. **Description**: Product (item) name. `Nominal`.
4. **Quantity**:  The quantities of each product (item) per transaction. Numeric.
5. **InvoiceDate**: `Invoice Date` and `time`. `Numeric`, the day and time when each transaction was generated.
6. **UnitPrice**: `Unit price`. `Numeric`, `Product price` per unit in sterling.
7. **CustomerID**: `Customer number`. `Nominal`, a 5-digit integral number uniquely assigned to each customer.
8. **Country**: `Country name`. `Nominal`, the name of the country where each customer resides.

#### DataFrame 
![data init head](https://user-images.githubusercontent.com/25388109/86505675-d220f580-bdbf-11ea-8260-c165bf645c63.png)


## Code

Template codde is provided in the `E-Commerce Customer Segmentation.ipynb` notebook file. You will also be required to use the `data.csv` dataset file to complete your work. While some code has already been implemented to get you started, you will need to implement additional functionality when requested to successfully complete the project. 

## Run

In a terminal or command window, navigate to the top-level project directory `E-Commerce Customer Segmentation.ipynb`/ (that contains this README) and run one of the following commands:

When you're ready, fire up the notebook.

```ipython notebook E-Commerce Customer Segmentation.ipynb```

or

```jupyter notebook E-Commerce Customer Segmentation.ipynb```

This will open the Jupyter Notebook software and project file in your browser.

### Streamlit Web App

You can also run the interactive web app:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

### Customer Intelligence and Targeting Engine

The web app includes a real decision-support layer:

- Lifecycle stages (New Customer, Active, Loyal, At Risk, Low Engagement)
- Engagement and opportunity scores (0-100, percentile-based)
- Category concentration and breadth signals
- Recommended campaign actions per customer
- Target list builder for retain, win back, upsell, cross sell, VIP, activation
- Customer profile lookup and downloadable target lists
- Slide-ready executive summary with business KPIs and exportable summary tables

This is designed to be interview-ready: it translates analytics into actions.

## Deployment

This repo is ready for:

- Streamlit Cloud
- Hugging Face Spaces

If you deploy it, point the app entry file to `app.py` and use the packages in `requirements.txt`.
The `.streamlit/config.toml` file already includes a light theme and headless server defaults.


## Interview Playbook

Use this section as your live presentation script.

### 1. One-Minute Pitch

You can describe the project like this:

> I built a customer intelligence and targeting engine for an ecommerce dataset. It starts by clustering products from descriptions, then builds customer features from purchase behavior, and finally turns those signals into business actions like retain, win-back, upsell, and VIP targeting.

The key idea is that this is not just segmentation. It is a decision-support system for marketing.

### 2. What Problem It Solves

The business problem is simple:

- The ecommerce team has a lot of transaction data
- Raw data alone does not tell them who to target
- Marketing needs a ranked list of customers and a reason for each recommendation

This project solves that by converting transactions into:

- customer segments
- customer scores
- lifecycle stages
- campaign actions
- exportable audience lists

### 3. Recommended Demo Flow

Show the app in this order:

1. `Executive Overview`
2. `Targeting Engine`
3. `Product Intelligence`
4. `Customer Segmentation`
5. `Model Lab`
6. `Prediction`

That order works well because it goes from business value to technical proof.

### 4. What To Say On Each Screen

#### Executive Overview

Show this first.

Say:

- "This screen gives the business summary in one place."
- "It shows the number of customers analyzed, VIP customers, at-risk customers, and high-potential customers."
- "I also export a slide-ready KPI table so it can be used directly in a presentation."

Use this screen to establish business value before explaining the algorithm.

#### Targeting Engine

This is the most important screen for an interview.

Say:

- "This is the action layer."
- "Customers are scored on value, engagement, freshness, and category breadth."
- "I convert those scores into lifecycle stages like VIP, Loyal, At Risk, and High Potential."
- "Then I generate a recommended campaign action for each customer."

Show the filter dropdown and explain that each objective creates a different audience:

- `retain` targets valuable customers worth protecting
- `win back` targets at-risk customers
- `upsell` targets customers with growth potential
- `cross sell` targets category specialists and broad buyers
- `high value` targets the highest spenders
- `vip` targets the premium audience
- `activation` targets new or low-engagement customers

Then show the lookup box for a single `CustomerID`.

Explain that this lets a marketer inspect one customer, not just a segment.

#### Product Intelligence

Say:

- "I grouped product descriptions into clusters so the company can see what kinds of products people buy."
- "This creates product categories from text using TF-IDF and KMeans."
- "It gives me interpretable category names, top keywords, and a word cloud."

This is useful because it connects product behavior to customer behavior.

#### Customer Segmentation

Say:

- "Here I aggregate transaction behavior into customer-level features."
- "I use recency, frequency, monetary value, number of products, and category concentration."
- "Then I cluster customers into 11 groups and visualize them with PCA."

This screen is where you explain the core feature engineering.

#### Model Lab

Say:

- "I compare several classifiers to see which one predicts customer segment best."
- "The goal is not just accuracy. I want a model that is stable and explainable."
- "The best model is shown here with a confusion matrix."

This screen shows that you evaluated the segmentation signal instead of stopping at clustering.

#### Prediction

Say:

- "This is the practical use case."
- "A user can enter a basket profile for a new customer and the app predicts the segment."
- "That makes the project useful for future customers, not only historical analysis."

### 5. How The Code Maps To The UI

When asked about code, connect each tab to the file that powers it.

- [app.py](C:/Workspace/E-Commerce-Customer-Segmentation-Project/app.py)
  - Streamlit UI and tab layout
  - executive summary cards
  - export buttons
  - customer lookup

- [src/data.py](C:/Workspace/E-Commerce-Customer-Segmentation-Project/src/data.py)
  - dataset loading
  - cleaning
  - zip fallback

- [src/features.py](C:/Workspace/E-Commerce-Customer-Segmentation-Project/src/features.py)
  - product clustering from descriptions
  - customer feature engineering
  - customer cluster generation

- [src/intelligence.py](C:/Workspace/E-Commerce-Customer-Segmentation-Project/src/intelligence.py)
  - customer scores
  - lifecycle stages
  - campaign actions
  - target selection logic

- [src/models.py](C:/Workspace/E-Commerce-Customer-Segmentation-Project/src/models.py)
  - classifier benchmarking
  - accuracy and F1 comparison
  - confusion matrices

- [src/viz.py](C:/Workspace/E-Commerce-Customer-Segmentation-Project/src/viz.py)
  - country distribution
  - word cloud

### 6. The Business Story Behind The Engine

If the interviewer asks why you built it this way, say:

- "I intentionally used explainable scoring rather than a black-box recommendation system."
- "Marketing teams need to know why a customer is being targeted."
- "The scores make the model easy to defend, and the actions make it easy to use."

That is the strongest framing for this project.

### 7. A Simple Closing Statement

Use this at the end of your demo:

> This project takes raw ecommerce transactions and turns them into an actionable marketing system. It does not just segment customers, it tells the business who to target, why to target them, and what action to take next.

### 8. Short Answers To Likely Questions

- “Why clustering?”
  - To discover natural groups in products and customer behavior without assuming the labels first.

- “Why scores instead of only segments?”
  - Scores make the output actionable and prioritizable for marketing.

- “Why a separate intelligence layer?”
  - Because business users need ranked audiences and recommendations, not just charts.

- “Why did you include export buttons?”
  - So the outputs can be used immediately in slide decks and campaign planning.

- “What makes this interview-ready?”
  - The app shows business impact, technical depth, and a direct path from analysis to action.


# Data Exploration

![newplot](https://user-images.githubusercontent.com/25388109/86505481-152d9980-bdbd-11ea-9d45-5a8292671f31.png)

From the Map, You'll see that the dataset is largely dominated by orders made from this first five Countries

* `United Knigdom` with `19857` customers
* `Germany` with `603` customers
* `France` with `458` customers
* `EIRE` with `319` customers
* `Belgium` with `119` customers



#### keywords Word Occurence 

![word occurence 1](https://user-images.githubusercontent.com/25388109/86505722-4fe50100-bdc0-11ea-9a91-b4f971b594f3.png)
![word occurence 11](https://user-images.githubusercontent.com/25388109/86505724-52475b00-bdc0-11ea-8373-07fef750c573.png)
![keywords occurence 3](https://user-images.githubusercontent.com/25388109/86505803-11037b00-bdc1-11ea-84cc-7bae63eb13e1.png)



#### Product Content Word cloud

![word cloud](https://user-images.githubusercontent.com/25388109/86505858-8ec78680-bdc1-11ea-8fcc-5354a5767830.png)



#### PCA Customer category analysis

![PCA analysis 11](https://user-images.githubusercontent.com/25388109/86505918-18775400-bdc2-11ea-9508-40b33ddc3da9.png)


#### Customers morphology


![customer morphology 1](https://user-images.githubusercontent.com/25388109/86505974-a81d0280-bdc2-11ea-9eb7-cc42b2fe055a.png)
![customer morphology 11](https://user-images.githubusercontent.com/25388109/86505976-ac492000-bdc2-11ea-935b-c59341fecd37.png)



#### Classifiers and respective learning curves


![adaboost_learning_curve](https://user-images.githubusercontent.com/25388109/86506016-1feb2d00-bdc3-11ea-81bc-5ca083bf8916.png)
![decision_tree_learning curve](https://user-images.githubusercontent.com/25388109/86506017-211c5a00-bdc3-11ea-8813-0f0d7f3b2222.png)
![gradient_boosting_clf_learning_curve](https://user-images.githubusercontent.com/25388109/86506018-21b4f080-bdc3-11ea-916e-ee4270d2579b.png)
![knn_learning curve](https://user-images.githubusercontent.com/25388109/86506019-224d8700-bdc3-11ea-992c-e43120a2d454.png)
![lr_learning curve](https://user-images.githubusercontent.com/25388109/86506021-24afe100-bdc3-11ea-87ab-110886ca2f91.png)
![random_forest_learning_curve](https://user-images.githubusercontent.com/25388109/86506022-25487780-bdc3-11ea-88a8-5ba35d71c89f.png)


# Conclusion

The work described in this notebook is based on a `database` providing details on purchases made on an `E-commerce` platform over a period of one year. Each entry in the dataset describes the purchase of a `product`, by a `particular customer` and at a given `date`. In total, approximately  `∼4000 clients` appear in the database. Given the available information, I decided to develop a `classifier` that allows to anticipate the type of purchase that a customer will make, as well as the number of visits that he will make during a year, and this from its first visit to the `E-commerce site`.

The first stage of this work consisted in describing the `different products` sold by the `site`, which was the subject of a first classification. There, I grouped the different products into `5 main categories of goods`. 

In a second step, I performed a `classification of the customers` by analyzing their consumption habits over a period of `10 months`. I have classified clients into `11 major categories` based on the type of products they usually buy, the number of visits they make and the amount they spent during the 10 months. Once these categories established, I finally trained several classifiers whose objective is to be able to classify constomers in one of these `11 categories` and this from their first purchase. For this, the classifier is based on `5 variables` which are:

* **mean**: amount of the basket of the current purchase

* **categ_N** with **N∈[0:4]**: percentage spent in product category with index  **N**

Finally, the quality of the `predictions` of the different `classifiers` was tested over the last two months of the dataset. 

The data were then processed in two steps:

`first`, all the data was considered (over the `2 months`) to define the category to which each client belongs, and then, the classifier predictions were compared with this category assignment. I then found that `75%` of clients are awarded the right classes. The performance of the classifier therefore seems correct given the potential shortcomings of the current model. In particular, a bias that has not been dealt with concerns the seasonality of purchases and the fact that purchasing habits will potentially depend on the time of year (for example, `Christmas`). 

In practice, this seasonal effect may cause the categories defined over a `10-month` period to be quite different from those extrapolated from the last two months. In order to correct such bias, it would be beneficial to have data that would cover a longer period of time.

