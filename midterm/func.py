import pandas as pd
def func(x):
    z = 0
    result = []
    for _ in range(21): # 21 accounts for missing data when shifting later
        if x > 1:
            x = 0
        else:
            x = x + .2
        z = z + x
        result.append({'x': x, 'z': z })
    df = pd.DataFrame(result)
    df['x_n'] = df['x'].shift(-1)
    df['z_n'] = df['z'].shift(-1)
    return df