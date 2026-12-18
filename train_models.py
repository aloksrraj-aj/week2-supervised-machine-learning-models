import os, warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, ConfusionMatrixDisplay

RANDOM_STATE=42
os.makedirs("outputs",exist_ok=True)

# REGRESSION: predict a continuous numerical target
diabetes=load_diabetes(as_frame=True)
Xr,yr=diabetes.data,diabetes.target
Xrt,Xrv,yrt,yrv=train_test_split(Xr,yr,test_size=0.20,random_state=RANDOM_STATE)
reg_models={
 "Linear Regression":LinearRegression(),
 "Decision Tree Regressor":DecisionTreeRegressor(max_depth=4,random_state=RANDOM_STATE),
 "Random Forest Regressor":RandomForestRegressor(n_estimators=200,random_state=RANDOM_STATE),
 "KNN Regressor":Pipeline([("scaler",StandardScaler()),("model",KNeighborsRegressor(n_neighbors=5))])
}
reg_rows=[]
for name,m in reg_models.items():
 m.fit(Xrt,yrt); pred=m.predict(Xrv)
 reg_rows.append({"Model":name,"MAE":mean_absolute_error(yrv,pred),"RMSE":np.sqrt(mean_squared_error(yrv,pred)),"R2":r2_score(yrv,pred)})
reg_results=pd.DataFrame(reg_rows).sort_values("RMSE")
reg_results.to_csv("outputs/regression_model_comparison.csv",index=False)
pred=reg_models["Linear Regression"].predict(Xrv)
plt.figure(figsize=(7,5)); plt.scatter(yrv,pred,alpha=.7); lim=[min(yrv.min(),pred.min()),max(yrv.max(),pred.max())]; plt.plot(lim,lim,"--"); plt.xlabel("Actual target"); plt.ylabel("Predicted target"); plt.title("Linear Regression: Actual vs Predicted"); plt.tight_layout(); plt.savefig("outputs/regression_actual_vs_predicted.png",dpi=150); plt.close()

# CLASSIFICATION: predict a category
cancer=load_breast_cancer(as_frame=True)
Xc,yc=cancer.data,cancer.target
Xct,Xcv,yct,ycv=train_test_split(Xc,yc,test_size=.20,random_state=RANDOM_STATE,stratify=yc)
clf_models={
 "Logistic Regression":Pipeline([("scaler",StandardScaler()),("model",LogisticRegression(max_iter=5000,random_state=RANDOM_STATE))]),
 "Decision Tree Classifier":DecisionTreeClassifier(max_depth=4,random_state=RANDOM_STATE),
 "Random Forest Classifier":RandomForestClassifier(n_estimators=200,random_state=RANDOM_STATE),
 "KNN Classifier":Pipeline([("scaler",StandardScaler()),("model",KNeighborsClassifier(n_neighbors=5))])
}
clf_rows=[]; fitted={}
for name,m in clf_models.items():
 m.fit(Xct,yct); fitted[name]=m; pred=m.predict(Xcv); prob=m.predict_proba(Xcv)[:,1]
 clf_rows.append({"Model":name,"Accuracy":accuracy_score(ycv,pred),"Precision":precision_score(ycv,pred,zero_division=0),"Recall":recall_score(ycv,pred,zero_division=0),"F1":f1_score(ycv,pred,zero_division=0),"ROC_AUC":roc_auc_score(ycv,prob)})
clf_results=pd.DataFrame(clf_rows).sort_values("F1",ascending=False)
clf_results.to_csv("outputs/classification_model_comparison.csv",index=False)
best=clf_results.iloc[0]["Model"]; bp=fitted[best].predict(Xcv)
with open("outputs/classification_report.txt","w") as f: f.write(classification_report(ycv,bp,target_names=cancer.target_names))
disp=ConfusionMatrixDisplay.from_predictions(ycv,bp,display_labels=cancer.target_names,cmap="Blues"); disp.ax_.set_title("Confusion Matrix — "+best); plt.tight_layout(); plt.savefig("outputs/classification_confusion_matrix.png",dpi=150); plt.close()
rf=fitted["Random Forest Classifier"].named_steps["model"] if isinstance(fitted["Random Forest Classifier"],Pipeline) else fitted["Random Forest Classifier"]
imp=pd.Series(rf.feature_importances_,index=Xc.columns).sort_values(ascending=False).head(10); imp.to_csv("outputs/random_forest_top_10_features.csv",header=["Importance"])
plt.figure(figsize=(8,5)); imp.sort_values().plot(kind="barh"); plt.xlabel("Feature importance"); plt.title("Random Forest: Top 10 Feature Importances"); plt.tight_layout(); plt.savefig("outputs/random_forest_feature_importance.png",dpi=150); plt.close()
with open("outputs/run_summary.txt","w") as f:
 f.write("WEEK 2 MODEL RESULTS\\n\\nREGRESSION\\n"+reg_results.round(4).to_string(index=False)+"\\n\\nCLASSIFICATION\\n"+clf_results.round(4).to_string(index=False)+f"\\n\\nBest classification model by F1: {best}\\n")
print("REGRESSION RESULTS\\n",reg_results.round(4).to_string(index=False))
print("\\nCLASSIFICATION RESULTS\\n",clf_results.round(4).to_string(index=False))
print("\\nBest classification by F1:",best)
print("\\nSaved results and charts in outputs/.")
