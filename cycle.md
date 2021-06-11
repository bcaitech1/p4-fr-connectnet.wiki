- 사이클 스탭 수정법

```python

if options.optimizer.is_cycle:
        # 총 epoch마다 도는것을 1epoch에 3번돌도록 수정한것
        cycle = len(train_loader)//3 #len(train_data_loader) * options.num_epochs
        lr_scheduler = CircularLRBeta(
            optimizer, options.optimizer.lr, 10, 10, cycle, [0.95, 0.85]
        )
```
