# WTR27-WorldSense

本项目是Robocon 2027，BR感知与决策模块，主要思路是：

## 视觉部分

意在构建出一个全局的状态空间，包含全场已知建塔处的堆叠情况、双方位置与速度、对方预测意图、我方持有物品、剩余时间、当前估计得分和保护法则是否已解锁等。

### 全局的状态空间

给决策模型输出的是一个结构化的 World State，例如：

```python
state = {
    "time_remaining": 95,
    "our_robot": {
        "pose": [2.5, 1.8, 1.57],
        "holding": "sky_block"
    },
    "opponent_robot": {
        "pose": [3.2, 2.1, 0.0],
        "holding": "sky_block",
        "predicted_target": "tower_3",
        "estimated_arrival": 4.5
    },
    "tower_3": {
        "level": "L2",
        "base": "red",
        "middle": "blue",
        "top": None
    },
    "protection_unlocked": False
}
```

当然，实际的 World State肯定不止以上这些。

### 对手意图预测

根据最近一段时间的观测，判断对方下一步选择某个目标的概率，预测双方完成动作所需的时间。
可尝试使用Transformer 进行时序意图预测。

# 决策部分

根据得到的状态空间，利用神经网络实时选择最有利于获胜的行动，并输出离散的高维动作。

## 状态空间

接收视觉部分输入的状态空间。由于视觉存在遮挡和不确定性，策略还可以接收状态置信度或历史观测。

## 动作空间

策略只需要决定做什么、去哪里，输出高纬动作即可。具体的移动、抓取、放置、翻转由可靠的运动控制系统执行。
高维动作例如：

```python
actions = [
    "PLACE_BASE(tower_id)",
    "PLACE_MIDDLE(tower_id)",
    "PLACE_TOP(tower_id)",
    "FLIP_TOP(tower_id)",
    "PICK_FROM_TRANSFER",
    "FETCH_AND_PLACE_STONE",
    "WAIT_OR_REPOSITION"
]
```
