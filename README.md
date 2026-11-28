# pairwise-marbling

## 领域

游戏、图形与多媒体

## 主题

湿拓画的颜料平流与转印同步

## 说明

颜料平流按固定子步、流场按空间采样、颜料层按代际清理。

初始状态下 `imaging/marbling.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
