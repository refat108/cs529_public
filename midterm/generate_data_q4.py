import pandas as pd
import numpy as np
def q4_data(num_points = 100, add_noise = False):
    target_columns = ['delta_xk_1', 'delta_xk_2']
    xk_1 = 5
    xk_2 = 5

    data_dict = []
    for _ in range(num_points):
        xk_1_n = .9 * xk_1 + .2 * xk_2
        xk_2_n = .2 * xk_1 + .9 * xk_2
        data_dict.append({ 'xk_1': xk_1, 'xk_2': xk_2, 'delta_xk_1': xk_1_n - xk_1, 'delta_xk_2': xk_2_n - xk_2})
        xk_1 = xk_1_n
        xk_2 = xk_2_n
 
        
        
    
    df = pd.DataFrame(data_dict)
    if add_noise:
        noise = np.random.uniform(.5, 1, size=df[target_columns].shape)
        df[target_columns] = df[target_columns] + noise
    return df.dropna()


