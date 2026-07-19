# SHAP

Very brief notes on how SHAP is implemented for an access-control style dataset:

1. Train a classifier on access-control records (for example: `role`, `resource`, `action`, `time`, `location`) and target label (`allow`/`deny`).
2. Build a SHAP explainer from the trained model.
3. Compute SHAP values for evaluation samples.
4. Use SHAP plots (summary/force/waterfall) to show which features most influenced each access decision.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import shap

df = pd.read_csv("access_control.csv")
X = pd.get_dummies(df.drop(columns=["allow"]), drop_first=True)
y = df["allow"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = XGBClassifier(eval_metric="logloss")
model.fit(X_train, y_train)

explainer = shap.Explainer(model)
shap_values = explainer(X_test)
shap.summary_plot(shap_values, X_test)
```
