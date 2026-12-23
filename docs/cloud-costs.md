# Cost of the Proposed Cloud Architecture

The prototype runs on one machine. This page shows how the monthly cost of the proposed architecture on Amazon Web Services was estimated.

The prices are on-demand prices for Frankfurt (`eu-central-1`) in December 2026. The sizes suit HI-Small, which has about 5.9 payments a second, or 15.3 million in 30 days. A month has 730 hours for services that always run and 30 days for daily jobs. Data transfer is not included.

| Part              | Calculation                                                                               | Cost per month |
| ----------------- | ----------------------------------------------------------------------------------------- | -------------: |
| Payment stream    | 2 streams × (730 h × $0.018 per shard-hour + 15.3 million payments × $0.0175 per million) |         $26.82 |
| Scoring service   | 730 h × (1 vCPU × $0.04656 + 2 GB × $0.00511)                                             |         $41.45 |
| Dashboard         | 730 h × (1 vCPU × $0.04656 + 2 GB × $0.00511)                                             |         $41.45 |
| Alerts, audit log | 730 h × $0.037 + 20 GB × $0.274, both for two zones                                       |         $32.49 |
| Pipelines         | 30 days × 1/6 h × (4 vCPU × $0.04656 + 8 GB × $0.00511)                                   |          $1.14 |
| Data and models   | 0.9 GB × $0.0245                                                                          |          $0.02 |
| Monitoring        | 25 metrics × $0.30 + 25 alarms × $0.10                                                    |         $10.00 |
| Encryption        | 1 key × $1.00                                                                             |          $1.00 |
| **Total**         |                                                                                           |    **$154.36** |

The total is rounded only at the end, so it is one cent below the sum of the rounded rows.
