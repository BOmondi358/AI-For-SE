##Importng necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Dataset loading
df = pd.read_excel('week2data.xlsx')

# Dataset exploration
print(df.columns)
print(df.head())

# Renaming columns for clarity
df.columns = ['Entity', 'Code', 'Year', 'GDP_PPP', 'CO2_Emissions', 'CO2_Consumption_Emissions']

# Remove missing data
df = df.dropna(subset=['GDP_PPP', 'CO2_Emissions'])

#creating features and labels
# Features: GDP_PPP, Labels: CO2_Emissions
X = df[['GDP_PPP']]
y = df['CO2_Emissions']

# Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Creating and training the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

#Evaluating the model
y_pred = model.predict(X_test)

print("R-squared:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# Visualization
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual CO2 Emissions")
plt.ylabel("Predicted CO2 Emissions")
plt.title("Actual vs Predicted CO2 Emissions")
plt.show()




