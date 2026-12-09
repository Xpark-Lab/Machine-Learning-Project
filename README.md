# CSE425: Machine Learning Project

**Part A:** Chronic Kidney Disease (CKD) Classification  
**Part B:** Vehicle Fuel Economy (UCI Auto MPG) Regression

---

## Project Metadata

| Field | Details |
| :--- | :--- |
| **Student Name** | A. J. M Nayeem Sarder |
| **Student ID** | 2320668 |
| **Email** | 2320668@iub.edu.bd |
| **Course & Section** | CSE425 — Section 4 |
| **Instructor** | Kh Ehsanur Rahman |

---

## Repository Structure

* `CSE425_ML_Project_2320668.ipynb` — Fully executed, reproducible Jupyter Notebook covering **Part A (`A1–A4`)** and **Part B (`B1–B4`)** (`random_state = 42`).
* `CSE425_ML_Project_Report_2320668.docx` — Formatted short report containing preprocessing decisions, outlier justifications, 10-fold cross-validation tables, hyperparameter tuning results, held-out test metrics, embedded figures, and conclusions.
* `kidney_disease (1).csv` — Provided Chronic Kidney Disease dataset (400 patient records).
* `auto-mpg.data` & `auto-mpg.names` — Official UCI Auto MPG dataset (398 complete-target vehicle records).
* `MLearning_Assignment_2026.pdf` — Assignment specification.
* `requirements.txt` — Python package dependencies.

---

## Summary of Results

### Part A: Chronic Kidney Disease Classification (`CKD = 1`, `non-CKD = 0`)
* **Preprocessing (`A1`):** Stripped hidden tab/whitespace artefacts (`'ckd\t'`, `'\t?'`), excluded identifier `id`, dropped `167` records with missing categorical values (`400 → 233` retained: `135` non-CKD, `98` CKD), and applied leakage-free training-only mean imputation and `StandardScaler` inside `scikit-learn` `Pipeline` objects (`75%/25%` stratified split: `174` train, `59` test).
* **10-Fold CV (`A3`) & Tuning (`A4`):** Baseline Random Forest led 10-fold CV recall (`0.9732 ± 0.0537`), followed by Logistic Regression (`0.9571 ± 0.1286`) and Decision Tree (`0.9339 ± 0.0868`). Tuning Random Forest (`n_estimators=50, max_depth=3, min_samples_leaf=1`) raised 10-fold CV recall to **`0.9857 ± 0.0429`**.
* **Held-Out Test (`A2` & `A4`):** Achieved **`1.0000` CKD Recall** (`TP = 25, FN = 0, TN = 34, FP = 0`) on the 59-patient test partition.

### Part B: Vehicle Fuel Economy Regression (Target: `mpg`)
* **Preprocessing (`B1`):** Excluded `car_name`, converted `'?'` to `NaN` (`6` missing `horsepower` records, `0` missing `mpg`), performed a shuffled `75%/25%` split (`random_state = 42`: `298` train, `100` test), mean-imputed `horsepower` from training folds (`103.212 HP`), one-hot encoded `origin`, and standardized numerical features for `MLPRegressor`.
* **10-Fold CV (`B3`) & Tuning (`B4`):** Baseline `MLPRegressor((32,))` (`CV RMSE = 2.9860 ± 0.3427 MPG`, $R^2 = 0.8431$) outperformed OLS `LinearRegression` (`CV RMSE = 3.4976 ± 0.4772 MPG`, $R^2 = 0.7900$). Tuning to a two-layer ReLU network `(64, 32)` with `alpha = 1.0` and `learning_rate_init = 0.01` lowered CV RMSE to **`2.7261 ± 0.4355` MPG** ($R^2 = 0.8622$).
* **Held-Out Test (`B2` & `B4`):** OLS achieved `Test RMSE = 2.9859 MPG` ($R^2 = 0.8430$), Baseline MLP achieved `Test RMSE = 2.5133 MPG` ($R^2 = 0.8888$), and **Tuned MLP** achieved **`Test RMSE = 2.3899 MPG`** (**$R^2 = 0.8994$**).
