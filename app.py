import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("pizza.csv")

modelo = LinearRegression()
x = df[["diametro"]]
y = df[["preco"]]

modelo.fit(x,y)  # Treinando o modelo

st.title("Modelo de Machine Learning para Prever o valor de uma pizza")
st.divider()

diametro = st.number_input("Digite o tamanho do diâmetro da pizza: ")

if diametro:
  preco_previsto = modelo.predict([[diametro]])[0][0]
  st.write(f"O valor da pizza com diâmetro de {diametro:.2f} cm é de: R${preco_previsto:.2f} reais")
  # Brincando um pouco, aparecendo balões sempre que fizer uma previsão
  st.balloons()

# para rodar o código -->  streamlit run app.py