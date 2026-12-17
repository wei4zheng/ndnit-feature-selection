**Table 3. Main results of the proposed method**

| Task | AUC, original | AUC, all | AUC, kept | Difference | LB | Median kept (quartiles) |
|---|---|---|---|---|---|---|
| T1 (Taiwan, China) | 0.9363 | 0.9363 | 0.9297 | −0.0066 | −0.0129 | 20 of 93 (8–50) |
| P5 (Poland) | 0.8538 | 0.9267 | 0.9286 | +0.0019 | −0.0005 | 50 of 69 (50–50) |
| P4 (Poland) | 0.8184 | 0.8733 | 0.8739 | +0.0006 | −0.0028 | 50 of 71 (50–71) |
| P3 (Poland) | 0.8232 | 0.8953 | 0.8928 | −0.0025 | −0.0054 | 73 of 73 (50–73) |
| P2 (Poland) | 0.8355 | 0.9064 | 0.9004 | −0.0061 | −0.0109 | 30 of 73 (30–50) |
| P1 (Poland) | 0.8904 | 0.9324 | 0.9266 | −0.0058 | −0.0120 | 15 of 73 (15–35) |


**Table 4. PR-AUC and recall at 10%**

| Task | PR-AUC, original | PR-AUC, all | PR-AUC, kept | Recall, original | Recall, all | Recall, kept |
|---|---|---|---|---|---|---|
| T1 (Taiwan, China) | 0.427 | 0.427 | 0.396 | 0.770 | 0.770 | 0.743 |
| P5 (Poland) | 0.381 | 0.560 | 0.570 | 0.554 | 0.737 | 0.745 |
| P4 (Poland) | 0.320 | 0.430 | 0.438 | 0.507 | 0.616 | 0.616 |
| P3 (Poland) | 0.330 | 0.458 | 0.448 | 0.487 | 0.648 | 0.642 |
| P2 (Poland) | 0.356 | 0.538 | 0.529 | 0.508 | 0.675 | 0.656 |
| P1 (Poland) | 0.520 | 0.663 | 0.652 | 0.613 | 0.716 | 0.711 |


**Table 5. Results without columns for missing values**

| Task | AUC, all | AUC, kept | Difference | LB | Median kept (quartiles) |
|---|---|---|---|---|---|
| T1 (Taiwan, China) | 0.9363 | 0.9297 | −0.0066 | −0.0129 | 20 of 93 (8–50) |
| P5 (Poland) | 0.8538 | 0.8534 | −0.0004 | −0.0035 | 63 of 63 (50–63) |
| P4 (Poland) | 0.8184 | 0.8194 | +0.0010 | −0.0043 | 50 of 62 (50–62) |
| P3 (Poland) | 0.8232 | 0.8218 | −0.0015 | −0.0061 | 63 of 63 (50–63) |
| P2 (Poland) | 0.8355 | 0.8343 | −0.0012 | −0.0044 | 56.5 of 63 (50–63) |
| P1 (Poland) | 0.8904 | 0.8889 | −0.0015 | −0.0080 | 46.5 of 63 (15–63) |


**Table 6. Rules for the number of columns: median number (LB)**

| Rule | T1 (Taiwan, China) | P5 (Poland) | P4 (Poland) | P3 (Poland) | P2 (Poland) | P1 (Poland) |
|---|---|---|---|---|---|---|
| Proposed test, margin 0.02 | 20 (−0.0129) | 50 (−0.0005) | 50 (−0.0028) | 73 (−0.0054) | 30 (−0.0109) | 15 (−0.0120) |
| Proposed test, margin 0.01 | 93 (−0.0044) | 50 (0.0000) | 71 (−0.0013) | 73 (−0.0021) | 50 (−0.0024) | 50 (−0.0057) |
| Proposed test, margin 0.03 | 8 (−0.0192) | 50 (−0.0072) | 50 (−0.0112) | 50 (−0.0177) | 30 (−0.0161) | 15 (−0.0209*) |
| Ten columns | 10 (−0.0150) | 10 (−0.0784*) | 10 (−0.0912*) | 10 (−0.0781*) | 10 (−0.0524*) | 10 (−0.0418*) |
| Highest inner AUC | 93 (−0.0021) | 50 (+0.0004) | 71 (−0.0011) | 73 (−0.0021) | 73 (−0.0016) | 30 (−0.0041) |
| One standard deviation | 8 (−0.0187) | 50 (−0.0139) | 50 (−0.0207*) | 50 (−0.0178) | 30 (−0.0118) | 15 (−0.0185) |


**Table 7. Nine rankings with the same test, with columns for missing values: median number (LB)**

| Ranking | T1 (Taiwan, China) | P5 (Poland) | P4 (Poland) | P3 (Poland) | P2 (Poland) | P1 (Poland) |
|---|---|---|---|---|---|---|
| Proposed ranking | 20 (−0.0129) | 50 (−0.0005) | 50 (−0.0028) | 73 (−0.0054) | 30 (−0.0109) | 15 (−0.0120) |
| Dependency only | 15 (−0.0112) | 50 (−0.0058) | 50 (+0.0015) | 50 (−0.0054) | 30 (−0.0057) | 30 (−0.0109) |
| Supervised redundancy only | 30 (−0.0095) | 50 (−0.0070) | 50 (−0.0046) | 50 (−0.0067) | 30 (−0.0108) | 30 (−0.0102) |
| JMI | 20 (−0.0101) | 50 (−0.0094) | 30 (−0.0027) | 50 (−0.0049) | 50 (−0.0078) | 50 (−0.0104) |
| CMIM | 15 (−0.0104) | 30 (−0.0085) | 30 (+0.0023) | 50 (−0.0049) | 30 (−0.0070) | 30 (−0.0110) |
| mRMR | 20 (−0.0128) | 50 (−0.0051) | 50 (+0.0006) | 50 (−0.0042) | 50 (−0.0071) | 50 (−0.0089) |
| AUC of single columns | 30 (−0.0084) | 69 (−0.0092) | 50 (−0.0081) | 50 (−0.0071) | 50 (−0.0083) | 73 (0.0000) |
| LASSO | 15 (−0.0143) | 30 (−0.0119) | 50 (−0.0054) | 50 (−0.0080) | 20 (−0.0110) | 20 (−0.0113) |
| Random forest importance | 20 (−0.0076) | 20 (−0.0079) | 15 (−0.0048) | 17.5 (−0.0045) | 30 (−0.0057) | 25 (−0.0098) |


**Table 8. Nine rankings with the same test, without columns for missing values: median number (LB)**

| Ranking | T1 (Taiwan, China) | P5 (Poland) | P4 (Poland) | P3 (Poland) | P2 (Poland) | P1 (Poland) |
|---|---|---|---|---|---|---|
| Proposed ranking | 20 (−0.0129) | 63 (−0.0035) | 50 (−0.0043) | 63 (−0.0061) | 56.5 (−0.0044) | 46.5 (−0.0080) |
| Dependency only | 15 (−0.0112) | 50 (−0.0048) | 50 (−0.0001) | 50 (−0.0051) | 50 (+0.0002) | 50 (−0.0080) |
| Supervised redundancy only | 30 (−0.0095) | 63 (−0.0019) | 62 (−0.0054) | 63 (−0.0070) | 56.5 (−0.0060) | 56.5 (−0.0038) |
| JMI | 20 (−0.0101) | 35 (−0.0060) | 30 (−0.0042) | 25 (−0.0100) | 50 (−0.0074) | 20 (−0.0151) |
| CMIM | 15 (−0.0104) | 20 (−0.0040) | 20 (−0.0068) | 17.5 (−0.0067) | 20 (−0.0091) | 20 (−0.0101) |
| mRMR | 20 (−0.0128) | 30 (−0.0066) | 50 (−0.0036) | 50 (−0.0058) | 30 (−0.0107) | 30 (−0.0072) |
| AUC of single columns | 30 (−0.0084) | 63 (−0.0065) | 62 (−0.0050) | 50 (−0.0032) | 50 (−0.0049) | 50 (−0.0017) |
| LASSO | 15 (−0.0143) | 50 (−0.0117) | 30 (−0.0031) | 50 (−0.0028) | 50 (−0.0014) | 30 (−0.0132) |
| Random forest importance | 20 (−0.0076) | 15 (−0.0102) | 15 (−0.0044) | 15 (−0.0099) | 20 (−0.0086) | 20 (−0.0137) |


**Table 9. Results by classifier**

| Task | Classifier | AUC, original | AUC, all | AUC, kept | LB | Median kept |
|---|---|---|---|---|---|---|
| T1 (Taiwan, China) | Logistic regression | 0.9293 | 0.9293 | 0.9241 | −0.0180 | 2 |
| T1 (Taiwan, China) | SVM | 0.9292 | 0.9292 | 0.9255 | −0.0119 | 50 |
| T1 (Taiwan, China) | Random forest | 0.9441 | 0.9441 | 0.9321 | −0.0212* | 17.5 |
| T1 (Taiwan, China) | Gradient boosting | 0.9425 | 0.9425 | 0.9372 | −0.0132 | 50 |
| P5 (Poland) | Logistic regression | 0.7927 | 0.9234 | 0.9192 | −0.0108 | 69 |
| P5 (Poland) | SVM | 0.7599 | 0.9026 | 0.9101 | +0.0003 | 50 |
| P5 (Poland) | Random forest | 0.9080 | 0.9223 | 0.9266 | −0.0013 | 50 |
| P5 (Poland) | Gradient boosting | 0.9549 | 0.9586 | 0.9585 | −0.0056 | 50 |
| P4 (Poland) | Logistic regression | 0.7386 | 0.8468 | 0.8447 | −0.0075 | 71 |
| P4 (Poland) | SVM | 0.7398 | 0.8378 | 0.8407 | −0.0046 | 50 |
| P4 (Poland) | Random forest | 0.8714 | 0.8803 | 0.8844 | −0.0040 | 50 |
| P4 (Poland) | Gradient boosting | 0.9237 | 0.9284 | 0.9258 | −0.0075 | 60.5 |
| P3 (Poland) | Logistic regression | 0.7525 | 0.8764 | 0.8764 | 0.0000 | 73 |
| P3 (Poland) | SVM | 0.7379 | 0.8674 | 0.8636 | −0.0115 | 50 |
| P3 (Poland) | Random forest | 0.8760 | 0.8988 | 0.8924 | −0.0129 | 50 |
| P3 (Poland) | Gradient boosting | 0.9265 | 0.9387 | 0.9387 | 0.0000 | 73 |
| P2 (Poland) | Logistic regression | 0.7699 | 0.8880 | 0.8819 | −0.0174 | 30 |
| P2 (Poland) | SVM | 0.7608 | 0.8843 | 0.8814 | −0.0107 | 30 |
| P2 (Poland) | Random forest | 0.8792 | 0.9123 | 0.9044 | −0.0144 | 30 |
| P2 (Poland) | Gradient boosting | 0.9322 | 0.9411 | 0.9337 | −0.0137 | 50 |
| P1 (Poland) | Logistic regression | 0.8455 | 0.9126 | 0.9133 | −0.0128 | 17.5 |
| P1 (Poland) | SVM | 0.8521 | 0.9263 | 0.9237 | −0.0139 | 15 |
| P1 (Poland) | Random forest | 0.9113 | 0.9311 | 0.9206 | −0.0231* | 15 |
| P1 (Poland) | Gradient boosting | 0.9527 | 0.9596 | 0.9490 | −0.0171 | 50 |


**Section 5.1. Kept columns against reference points**

| Task | Random: difference | Random: adjusted p | Altman: difference | Altman: adjusted p |
|---|---|---|---|---|
| T1 (Taiwan, China) | +0.0319 | 3.2e-03 | +0.0121 | 1.0e-02 |
| P5 (Poland) | +0.0271 | 1.9e-03 | +0.2247 | 5.1e-12 |
| P4 (Poland) | +0.0163 | 1.8e-04 | +0.2000 | 7.8e-14 |
| P3 (Poland) | +0.0151 | 2.9e-04 | +0.1756 | 2.5e-12 |
| P2 (Poland) | +0.0492 | 2.8e-07 | +0.1756 | 1.1e-13 |
| P1 (Poland) | +0.0497 | 5.5e-08 | +0.1124 | 1.7e-10 |


**Section 5.2. Columns for missing values**

| Task | Kept minus original | LB | AUC of these columns alone |
|---|---|---|---|
| P5 (Poland) | +0.0748 | +0.0677 | 0.8200 |
| P4 (Poland) | +0.0555 | +0.0463 | 0.6880 |
| P3 (Poland) | +0.0695 | +0.0591 | 0.7463 |
| P2 (Poland) | +0.0649 | +0.0529 | 0.7461 |
| P1 (Poland) | +0.0362 | +0.0216 | 0.7519 |


**Section 5.6. Stability index of the kept columns**

| Task | Logistic regression | SVM | Random forest | Gradient boosting |
|---|---|---|---|---|
| T1 (Taiwan, China) | 0.10 | 0.24 | 0.67 | 0.52 |
| P5 (Poland) | 0.19 | 0.79 | 0.79 | 0.79 |
| P4 (Poland) | 0.02 | 0.86 | 0.86 | 0.32 |
| P3 (Poland) | 0.79 | 0.50 | 0.80 | 0.79 |
| P2 (Poland) | 0.68 | 0.70 | 0.80 | 0.70 |
| P1 (Poland) | 0.69 | 0.79 | 0.82 | 0.54 |


**Section 5.6. Sensitivity on P1 without columns for missing values**

| Setting | Median number | LB |
|---|---|---|
| radius 0.10 | 46.5 | −0.0097 |
| radius 0.20 | 56.5 | −0.0065 |
| no winsorizing | 50 | −0.0065 |

LB: one-sided 95% lower bound of the difference in mean AUC from all columns. *: −0.02 or below.
