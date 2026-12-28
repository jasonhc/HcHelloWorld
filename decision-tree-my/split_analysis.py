import numpy as np
import pandas as pd


def gini(X):
    # use iloc to pick the last column, use normalize=True to get the probability of each type instead of frequency
    p = X.iloc[:,-1].value_counts(normalize=True)
    # calculate gini index
    return 1-np.sum(p**2)

def entropy(X):
    # use iloc to pick the last column, use normalize=True to get the probability of each type instead of frequency
    p = X.iloc[:,-1].value_counts(normalize=True)
    # calculate entropy
    return -np.sum(p*np.log2(p))

def classify(X):
    # https://pandas.pydata.org/docs/reference/api/pandas.Series.idxmax.html#pandas-series-idxmax
    # return the row label (classification) of the maximum value
    common_class = X.iloc[:,-1].value_counts().idxmax()
    return common_class

# 对一个DataFrame, 在给定的一组分割点中寻找最佳的分割点
def find_best_split(df, axis, split_points):
    rows = []
    for t in split_points:
        left = df[df[axis] <= t]
        right = df[df[axis] > t]
        if left.empty or right.empty:
            continue

        gini_value = (len(left) * gini(left) + len(right) * gini(right)) / len(df)
        entropy_value = (len(left) * entropy(left) + len(right) * entropy(right)) / len(df)
        rows.append({
            "split": t,
            "gini": gini_value,
            "entropy": entropy_value,
            "left_child": left,
            "right_child": right,
            "left_pred": classify(left),
            "right_pred": classify(right),
        })

    splits = pd.DataFrame(rows)
    # print(splits.round(3).to_string(index=False))
    return splits.loc[splits["gini"].idxmin()]


df = pd.read_csv("data1.csv", index_col=0)

split_points = np.arange(-9.5, 10, 1)
# 沿着x轴寻找最佳划分点
best_split_x = find_best_split(df, "x", split_points)
print(f"\nBest split: {best_split_x['split']} (Gini={best_split_x['gini']:.3f})")

# 根据上面的最佳划分, 对于left, right再分别沿着y轴寻找最佳划分点
best_split_left_y = find_best_split(best_split_x["left_child"], "y", split_points)
print(f"\nBest split for left child: {best_split_left_y['split']} (Gini={best_split_left_y['gini']:.3f})")

best_split_right_y = find_best_split(best_split_x["right_child"], "y", split_points)
print(f"\nBest split for right child: {best_split_right_y['split']} (Gini={best_split_right_y['gini']:.3f})")