import numpy as np
import csv

def carregar_dados_csv(caminho_arquivo):
    """Lê o CSV e retorna as matrizes X (jardas por tentativa) e y (pontos feitos)"""
    X = []
    y = []
    with open(caminho_arquivo, 'r', encoding='utf-8') as f:
        leitor = csv.reader(f)
        next(leitor)
        for linha in leitor:
            try:
                X.append([float(linha[2])])
                y.append(float(linha[3]))
            except ValueError:
                continue
    return np.array(X), np.array(y)

def ajustar_regressao_linear(X, y):
    """Calcula os coeficientes usando a equação normal: beta = (X^T X)^-1 X^T y"""
    X_design = np.column_stack((np.ones(X.shape[0]), X))
    
    # Aplica a fórmula matricial
    beta = np.linalg.inv(X_design.T @ X_design) @ X_design.T @ y
    return beta

def prever(X, beta):
    """Calcula as predições y_hat = X * beta"""
    X_design = np.column_stack((np.ones(X.shape[0]), X))
    return X_design @ beta

# Resolução do problema 1

# Carregando os dados
X, y = carregar_dados_csv('qb_2004.csv')

beta = ajustar_regressao_linear(X, y)
intercepto = beta[0]
inclinacao = beta[1]

print("====== Item (a)")
print(f"Interseção (beta_0): {intercepto:.4f}")
print(f"Inclinação (beta_1): {inclinacao:.4f}\n")

x_b = np.array([[7.5]])
pred_b = intercepto + inclinacao * 7.5
print("====== Item (b)")
print(f"Pontuação estimada para 7.5 jardas: {pred_b:.4f}\n")

mudanca_c = -inclinacao
print("====== Item (c)")
print(f"Mudança na pontuação ao diminuir 1 jarda: {mudanca_c:.4f} pontos\n")

x_d = 7.21
pred_d = intercepto + inclinacao * x_d

indices_721 = np.where(np.isclose(X[:, 0], x_d))[0]
print("====== Item (d)")
print(f"Valor ajustado (y_hat) para x = 7.21: {pred_d:.4f}")
for idx in indices_721:
    y_real = y[idx]
    residuo = y_real - pred_d
    print(f"Valor observado: {y_real} | Resíduo correspondente: {residuo:.4f}")
print("\n")

y_ajustado = prever(X, beta)
residuos = y - y_ajustado

print("====== Item (e): Tabela de Resíduos ")
print(f"{'Obs (i)':<10} | {'Valor Observado (y)':<20} | {'Valor Ajustado (y_hat)':<25} | {'Resíduo (e)':<15}")
print("-" * 75)
for i in range(len(y)):
    print(f"{i+1:<10} | {y[i]:<20.4f} | {y_ajustado[i]:<25.4f} | {residuos[i]:<15.4f}")