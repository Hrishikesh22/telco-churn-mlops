# Dataset provenance

Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv

The public IBM sample describes a fictional telecom company, with 7,043 rows and 21 raw columns including customer ID and the target. It is not Ribbon or Fraunhofer data. The downloader retrieves the original CSV and checks the SHA-256 digest recorded in churn/data.py. Raw CSV is not included in the distributed archive. Review the upstream terms before redistributing its data.

Run: python -m churn.data
