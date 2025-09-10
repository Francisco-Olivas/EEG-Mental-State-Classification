import numpy as np
import pandas as pd

# Load the .npz file
nombre="7-FINALO-1754004136917.npz"
data = np.load(nombre)

print("Keys:")
print(data.files)

array = data['Data']

df = pd.DataFrame(array)
nombrecsv= nombre[:-4]
df.to_csv(f'{nombrecsv}.csv', index=False)