import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.datasets import load_wine

from sklearn.model_selection import train_test_split, GridSearchCV

import matplotlib.pyplot as plt

wine = load_wine()

# feature로 사용할 데이터에서는 'target' 컬럼을 drop합니다.
# target은 'target' 컬럼만을 대상으로 합니다.
# X, y 데이터를 test size는 0.2, random_state 값은 42로 하여 train 데이터와 test 데이터로 분할합니다.

''' 코드 작성 바랍니다 '''
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['target']=wine.target
X = df.drop(columns=['target'])
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

####### A 작업자 작업 수행 #######

''' 코드 작성 바랍니다 '''
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import seaborn as sns

dt = DecisionTreeClassifier(random_state=42)

param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [2,3,4, 5],
    'min_samples_split': [2,5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search_dt = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1
)

grid_search_dt.fit(X_train, y_train)

print("최적의 하이퍼파라미터 조합:", grid_search_dt.best_params_)
print("최적 교차검증 정확도:", grid_search_dt.best_score_)

best_model = grid_search_dt.best_estimator_
importances = best_model.feature_importances_

plt.figure(figsize=(10,6))
sns.barplot(
    x=importances, 
    y=wine.feature_names, 
    palette="viridis"
)
plt.title("Feature Importance (Decision Tree)", fontsize=14)
plt.xlabel("Importance", fontsize=12)
plt.ylabel("Feature", fontsize=12)
plt.show()


####### B 작업자 작업 수행 #######

''' 코드 작성 바랍니다 '''