# Basic Link Prediction for Social Network Friend Recommendation

中文名称：社交网络好友预测基础项目：启发式方法与线性分类模型

## 项目背景

社交网络可以建模为无向图 `G=(V,E)`，节点表示用户，边表示好友关系。好友预测就是链路预测问题：根据已知好友关系，为尚未连接的节点对预测未来或隐藏的好友关系。

## 数据说明

数据文件：`data/faux_magnolia_edges.csv`

CSV 中 `V1,V2` 表示一条无向好友边。节点总数固定为 `N=1461`，节点编号范围是 `0` 到 `1460`。程序会删除自环、去重，并保留没有出现在边集中的孤立节点。

## 方法说明

项目实现课程 PPT 中的基础链路预测方法：

- CN: Common Neighbors
- JC: Jaccard Coefficient
- AA: Adamic-Adar
- RA: Resource Allocation
- PA: Preferential Attachment
- Logistic Regression: 使用上述 5 个启发式分数作为特征的线性二分类器

所有特征均只基于 `context_edges` 构造的图计算，避免使用完整图造成数据泄露。

## 指标定义

- ROC-AUC：衡量模型把真实边排在真实不存在边之前的概率。
- ROC Curve：通过改变阈值得到的 FPR-TPR 曲线。
- Precision@L：在全局候选边排序前 `L` 条中，属于隐藏测试正边的比例。这里不是 Average Precision。
- Recommendation Matrix R：形状为 `(N, top_L)`，每行给出对应节点按 Logistic Regression 概率排序的推荐好友。

## 运行方法

```bash
pip install -r requirements.txt
python src/main.py --data_path data/faux_magnolia_edges.csv --output_dir outputs --n_splits 5 --seed 42 --n_nodes 1461 --top_L 20
```

## 输出说明

- `outputs/metrics/summary_metrics.csv`：多次 split 的平均指标和标准差。
- `outputs/metrics/lr_weights.csv`：Logistic Regression 标准化特征权重。
- `outputs/recommendations/recommendation_matrix.csv`：推荐好友矩阵。
- `outputs/figures/auc_bar.png`：AUC 柱状图。
- `outputs/figures/precision_at_L.png`：Precision@L 折线图。
- `outputs/figures/roc_curves_split0.png`：第 0 次 split 的 ROC 曲线。
- `outputs/figures/lr_weights.png`：Logistic Regression 权重图。
- `outputs/figures/network_visualization.png`：社交网络可视化图。
