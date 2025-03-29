import pandas as pd
import numpy as np
def generate_data(num_points, add_noise = False):
    target_columns = ['xk+1', 'vk+1']
    vk = 10
    xk = 0

    data_dict = []
    for _ in range(num_points):
        xk_n = xk + 0.1*vk
        vk_n = vk
            
        if len(data_dict) > 0:
            last_data = data_dict[-1]
            data_dict.append({ 'xk': xk, 'vk': vk, 'xk-1': last_data['xk'], 'vk-1': last_data['vk'], 'xk+1': xk_n, 'vk+1': vk_n })
        else:
            data_dict.append({ 'xk': xk, 'vk': vk,  'xk-1': 0, 'vk-1': 0, 'xk+1': xk_n, 'vk+1': vk_n, })

        xk = xk_n
        vk = vk_n
        
        
    
    df = pd.DataFrame(data_dict)
    if add_noise:
        noise = np.random.uniform(.5, 1, size=df[target_columns].shape)
        df[target_columns] = df[target_columns] + noise
    return df.dropna()
