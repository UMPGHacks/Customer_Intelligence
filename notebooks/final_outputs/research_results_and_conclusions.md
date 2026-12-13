# Customer Segmentation — Final Results

## Final configuration
- Clustering algorithm: K-Means
- Final number of clusters: K = 5
- Customers analyzed: 5,026
- Total historical spend represented: $43,874,313.29

## Final segments
| Segment                   |   Customers |   Customers (%) |   Recency (days) |   Purchases / customer |   Avg. historical spend |   Spend / purchase |   Unique products |   Unique categories |   Purchases / active month |   Repeat purchase ratio |
|:--------------------------|------------:|----------------:|-----------------:|-----------------------:|------------------------:|-------------------:|------------------:|--------------------:|---------------------------:|------------------------:|
| Champions                 |        2333 |           46.42 |            243   |                  510   |               12283.1   |            23.7493 |               433 |                 196 |                    9.45833 |               0.114774  |
| Loyal / Growth Customers  |        1862 |           37.05 |            260   |                  135   |                3341.8   |            24.0702 |               123 |                  72 |                    3.852   |               0.0614955 |
| Emerging / Low-Engagement |         542 |           10.78 |            288.5 |                   31   |                 781.74  |            24.6358 |                29 |                  20 |                    2.60769 |               0.0146428 |
| Dormant / Low-Value       |           7 |            0.14 |            847   |                    3   |                  69.97  |            23.3233 |                 2 |                   1 |                    2       |               0.0230769 |
| At-Risk / Low-Activity    |         282 |            5.61 |            336   |                   27.5 |                 733.845 |            23.2529 |                25 |                  19 |                    3.1381  |               0.0228579 |

## Methodology

The study developed an unsupervised customer-segmentation framework using transaction-level
e-commerce data. Because the original dataset was approximately 36 GB, the analysis was
performed through staged processing and compact analytical outputs rather than repeatedly
loading the complete raw dataset.

Customer-level behavioral features were constructed from purchase history, including recency,
purchase frequency, monetary value, purchase intervals, product diversity, category diversity,
active months and repeat-purchase behavior. Skewed numerical variables were transformed where
appropriate and standardized before clustering.

K-Means clustering was evaluated across candidate values of K=2 through K=8 using inertia,
silhouette score and Davies-Bouldin index. K=5 was selected as the final operational solution
because it provided useful separation while producing business-interpretable customer groups.

Principal Component Analysis (PCA) was used for two-dimensional visualization of the
high-dimensional customer feature space. The final clusters were subsequently profiled using
behavioral and RFM characteristics. Business labels were assigned only after cluster profiling,
creating five actionable segments: Champions, Loyal / Growth Customers,
Emerging / Low-Engagement, Dormant / Low-Value, and At-Risk / Low-Activity.

The final segmentation was translated into targeted retention, growth and reactivation
strategies and exported into dashboard-ready datasets.


## Results

The final K-Means model generated five customer segments from 5,026 customers.
The largest segment was Champions, representing
46.42% of the customer base.

The highest purchase frequency was observed in the Champions
segment at 9.46 purchases per active month.
The highest spend per purchase was observed in the Emerging / Low-Engagement segment,
at approximately $24.64 per purchase.

The Dormant / Low-Value segment had the highest average recency
(847.0 days), indicating the greatest degree of inactivity.
This segment therefore represents a retention/reactivation priority rather than a growth
opportunity.

Overall, the results demonstrate that customer behavior is heterogeneous and that a single
marketing strategy is unlikely to be optimal across the entire customer base. The final
segmentation converts behavioral differences into operational customer-management strategies.


## Business recommendations
| Segment                   | Goal                   | Primary Action                                             | Priority   |
|:--------------------------|:-----------------------|:-----------------------------------------------------------|:-----------|
| Champions                 | Protect                | VIP loyalty, early access, premium cross-sell              | High       |
| Loyal / Growth Customers  | Grow                   | Bundles, personalized recommendations, loyalty progression | High       |
| Emerging / Low-Engagement | Activate               | Category discovery, onboarding and targeted offers         | Medium     |
| Dormant / Low-Value       | Selective reactivation | Low-cost win-back; suppress expensive blanket campaigns    | Low        |
| At-Risk / Low-Activity    | Retain                 | Personalized win-back and timely retention messaging       | High       |

## Limitations and future work
| Area                        | Limitation                                                                                                       | Future Work                                                                    |
|:----------------------------|:-----------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------|
| Unsupervised interpretation | Cluster labels are business interpretations rather than observed ground-truth classes.                           | Validate segments against future customer outcomes and campaign response.      |
| K-Means assumptions         | K-Means assumes centroid-based, roughly spherical structure in the transformed feature space.                    | Compare K-Means with GMM, hierarchical clustering or density-based approaches. |
| Temporal behavior           | The segmentation is primarily historical and does not itself forecast future churn.                              | Introduce time-windowed features and survival/churn modeling.                  |
| Causal inference            | The analysis identifies associations and behavioral groups; it does not prove campaign causality.                | Run controlled A/B tests on segment-specific interventions.                    |
| Extreme small segment       | The dormant segment is very small, so its profile should be monitored before broad operational decisions.        | Track the segment longitudinally and test whether the small group persists.    |
| Data quality                | Missing values, duplicate records and repeated purchase signatures require careful preprocessing and validation. | Build automated data-quality monitoring and incremental processing.            |
