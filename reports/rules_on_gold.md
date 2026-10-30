# Rules on gold labels

## CORD (dev + test, 200 receipts)

| Rule | Receipts flagged |
|---|---|
| items_sum_to_subtotal | 7 of 200 |
| subtotal_to_total | 7 of 200 |
| cash_minus_total_is_change | 7 of 200 |

Gold receipts passing every rule: 181 of 200

## GST invoices

| Split | Invoices | Flagged | Planted problems | Caught |
|---|---|---|---|---|
| train | 1000 | 0 | 0 | 0 |
| dev | 200 | 0 | 0 | 0 |
| test_seen | 150 | 0 | 0 | 0 |
| test_unseen | 150 | 0 | 0 | 0 |
| checks | 200 | 76 | 76 | 76 |
