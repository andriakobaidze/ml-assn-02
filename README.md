# IEEE-CIS Fraud Detection

## Kaggle კონკურსის მიმოხილვა
IEEE-CIS Fraud Detection არის კეგლის კონკურსი, სადაც მიზანია საბანკო ტრანზაქციებში თაღლითობის აღმოჩენა. მონაცემები მოიცავს 590,540 ტრანზაქციას 434 ფიჩერით. target ცვლადი არის isFraud, რომელიც მხოლოდ 3.5%-შია.

## მიდგომა
პრობლემის გადასაჭრელად გამოვიყენე სამი სხვადასხვა არქიტექტურა: Logistic Regression, XGBoost და Random Forest. თითოეული მოდელისთვის ჩავატარე Cleaning, Feature Engineering, Feature Selection და Hyperparameter Tuning. ყველა ექსპერიმენტი დავლოგე MLflow-ზე DagsHub-ის საშუალებით.

## რეპოზიტორიის სტრუქტურა
├── model_experiment_LogisticRegression.ipynb
├── model_experiment_XGBoost.ipynb
├── model_experiment_RandomForest.ipynb
├── model_inference.ipynb
├── graphs
└── README.md

### ფაილების აღწერა
- `model_experiment_LogisticRegression.ipynb` — Logistic Regression-ის ექსპერიმენტები
- `model_experiment_XGBoost.ipynb` — XGBoost-ის ექსპერიმენტები
- `model_experiment_RandomForest.ipynb` — Random Forest-ის ექსპერიმენტები
- `model_inference.ipynb` — საუკეთესო მოდელის გამოყენება test set-ზე და submission-ის გენერაცია
- `graphs` — გრაფების ფოლდერი
- `README.md` — პროექტის დოკუმენტაცია

## Feature Engineering
თითოეულ მოდელში შევქმენი შემდეგი ახალი ფიჩერები:

- `Transaction_hour` — ტრანზაქციის საათი
- `Transaction_dow` — ტრანზაქციის დღე კვირაში
- `is_night` — არის თუ არა ტრანზაქცია ღამის საათებში (00:00-06:00). თაღლითები ხშირად ღამით მოქმედებენ
- `is_round_amount` — არის თუ არა თანხა მრგვალი რიცხვი
- `TransactionAmt_log` — თანხის ლოგარითმი, რათა შევამციროთ extreme values-ის გავლენა
- `TransactionAmt_cents` — თანხის წილადი ნაწილი
- `email_match` — ემთხვევა თუ არა გამგზავნისა და მიმღების email დომენი
- `card1_count` — რამდენი ტრანზაქცია განხორციელდა ამ ბარათით
- `card1_amt_mean` — ბარათის საშუალო ტრანზაქციის თანხა
- `card1_amt_zscore` — რამდენად განსხვავდება ეს ტრანზაქცია ბარათის ტიპური თანხისგან
- `card1_amt_ratio` — ტრანზაქციის თანხის თანაფარდობა ბარათის საშუალოსთან

## Cleaning
სამივე მოდელისთვის გამოვიყენე შემდეგი მიდგომები:

- **Missing values** — წავშალეთ სვეტები, სადაც 80%-ზე მეტი მნიშვნელობა იყო ცარიელი (74 სვეტი)
- **კატეგორიული ცვლადები** — შევავსე "missing" მნიშვნელობით და გადავიყვანე რიცხვითში LabelEncoder-ით
- **რიცხვითი ცვლადები** — Logistic Regression-სა და Random Forest-ში შევავსე -999-ით, XGBoost-ში კი დავტოვეთ NaN, რადგან XGBoost თავისით ამუშავებს ცარიელ მნიშვნელობებს

## Feature Selection
სამი სხვადასხვა მიდგომა გავტესტე:

**Logistic Regression:**
- SelectKBest (f_classif, k=50) — შედეგი გაუარესდა (0.84 → 0.70), ამიტომ გადავინაცვლე სრულ ფიჩერებზე
- Correlation Filter (threshold=0.85) — 307 სვეტი წაიშალა, მაგრამ AUC გაუარესდა (0.8244 → 0.8055)
- საბოლოოდ გამოვიყენე სრული ფიჩერები

![LogReg Feature Selection](graphs/logreg_feature_selection.png)

**XGBoost:**
- XGBoost Feature Importance — შევინარჩუნე top 150 ფიჩერი
- შედეგი გაუმჯობესდა (0.9400 → 0.9419)

![XGBoost Feature Selection](graphs/xgb_feature_selection.png)

**Random Forest:**
- Random Forest Feature Importance — შევინარჩუნე top 100 ფიჩერი
- შედეგი გაუმჯობესდა (0.9196 → 0.9235)

![Random Forest Feature Selection](graphs/rf_feature_selection.png)

## Training

### გატესტილი მოდელები
| მოდელი | Val AUC | მდგომარეობა |
|--------|---------|-------------|
| Logistic Regression | 0.8244 | Underfitting |
| Random Forest | 0.9272 | Overfitting |
| XGBoost | 0.9460 | მცირე Overfitting |

![Model Comparison](graphs/model_comparison.png)

### Hyperparameter ოპტიმიზაცია

**Logistic Regression:**
- გავტესტე C=[0.01, 0.1, 1, 10] L1 და L2 penalty-თი
- შედეგი პრაქტიკულად არ შეიცვალა — AUC ყველა კონფიგურაციაში დარჩა ~0.82
- დასკვნა: LogReg ამ მონაცემებზე Underfitting-ს განიცდის, რეგულარიზაცია არ ეხმარება

![LogReg Hyperparameter Tuning](graphs/logreg_hyperparam_auc.png)

**XGBoost:**
- გავტესტეთ max_depth=[4,6,8], learning_rate=[0.02,0.05], reg_alpha, reg_lambda, subsample
- depth=4: Val AUC=0.9132, Gap=0.0079 (Underfitting)
- depth=8: Val AUC=0.9543, Gap=0.0248 (Overfitting)
- საუკეთესო: depth=8

![XGBoost Hyperparameter Tuning](graphs/xgb_hyperparam_auc.png)
![XGBoost Overfit Gap](graphs/xgb_overfit_gap.png)

**Random Forest:**
- გავტესტეთ max_depth=[8,15,20], min_samples_leaf=[5,10,50], max_features=0.5
- depth=8: Val AUC=0.8791, Gap=0.0053 (Underfitting)
- depth=20: Val AUC=0.9388, Gap=0.0473 (Overfitting)
- საუკეთესო: depth=20

![Random Forest Hyperparameter Tuning](graphs/rf_hyperparam_auc.png)
![Random Forest Overfit Gap](graphs/rf_overfit_gap.png)

### საბოლოო მოდელის შერჩევა
საუკეთესო მოდელად შევარჩიე **XGBoost** Val AUC=0.9460-ით. იგი შენახულია Pipeline-ად MLflow Model Registry-ში სახელით `XGBoost_Best`.

## MLflow Tracking
MLflow ექსპერიმენტების ბმული: https://dagshub.com/akoba23/ml-assn-02.mlflow

### ექსპერიმენტების სტრუქტურა
- `LogisticRegression_Training` — LogReg_Cleaning, LogReg_Encoding, LogReg_Feature_Engineering, LogReg_Feature_Selection, LogReg_Training_*, LogReg_Final_Pipeline
- `XGBoost_Training` — XGBoost_Cleaning, XGBoost_Feature_Engineering, XGBoost_Feature_Selection, XGBoost_Training_*, XGBoost_Final_Pipeline
- `RandomForest_Training` — RandomForest_Cleaning, RandomForest_Feature_Engineering, RandomForest_Feature_Selection, RandomForest_Training_*, RandomForest_Final_Pipeline

### ჩაწერილი მეტრიკები
- `train_auc` — სატრენინგო სეტზე AUC
- `val_auc` — საველიდაციო სეტზე AUC
- `overfit_gap` — სხვაობა train და val AUC-ს შორის

## საუკეთესო მოდელის შედეგები
- **მოდელი:** XGBoost (depth=8, lr=0.05, n_estimators=300)
- **Val AUC:** 0.9460
- **Kaggle Public Score:** 0.9218
- **Pipeline:** მოიცავს FraudPreprocessor და FraudFeatureEngineer ტრანსფორმერებს, პირდაპირ raw data-ზე მუშაობს
![](graphs/score.png)