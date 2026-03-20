import numpy as np
import csv

def carregar_dados_prob2(caminho_ficheiro):
    """Lê o CSV"""
    X = []
    y = []
    with open(caminho_ficheiro, 'r', encoding='utf-8') as f:
        leitor = csv.reader(f)
        next(leitor)
        for linha in leitor:
            try:
                y.append(float(linha[1]))
                X.append([float(linha[2]), float(linha[3])])
            except ValueError:
                continue
    return np.array(X), np.array(y)

def ajustar_regressao(X, y, usar_intercepto=True):
    """Calcula beta = (X^T X)^-1 X^T y. Permite forçar intercepto a zero."""
    if usar_intercepto:
        X_design = np.column_stack((np.ones(X.shape[0]), X))
    else:
        X_design = X
    
    beta = np.linalg.inv(X_design.T @ X_design) @ X_design.T @ y
    return beta

def prever(X, beta, usar_intercepto=True):
    """Calcula y_hat = X * beta"""
    if usar_intercepto:
        X_design = np.column_stack((np.ones(X.shape[0]), X))
    else:
        X_design = X
    return X_design @ beta

def calcular_metricas(y_real, y_pred, p):
    """Calcula R2, R2 ajustado, MSE, RMSE e MAE."""
    n = len(y_real)
    
    ss_res = np.sum((y_real - y_pred)**2)
    ss_tot = np.sum((y_real - np.mean(y_real))**2)
    
    r2 = 1 - (ss_res / ss_tot)
    r2_adj = 1 - ((1 - r2) * (n - 1) / (n - p - 1))
    
    mse = ss_res / n
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_real - y_pred))
    
    return r2, r2_adj, mse, rmse, mae

# Resolução do problema 2

# Carregar os dados
X_multi, y = carregar_dados_prob2('dose_radiacao_expandido.csv')

beta_multi = ajustar_regressao(X_multi, y)
print("====== Item (a) ======")
print(f"Intercepto (beta_0): {beta_multi[0]:.4f}")
print(f"Coeficiente Corrente (beta_1): {beta_multi[1]:.4f}")
print(f"Coeficiente Tempo (beta_2): {beta_multi[2]:.4f}\n")


X_novo = np.array([[15, 5]])
pred_15_5 = prever(X_novo, beta_multi)[0]
print("====== Item (b) ======")
print(f"Dose prevista para 15 mAmp e 5 min: {pred_15_5:.4f} rad\n")




y_pred_multi = prever(X_multi, beta_multi)
r2_multi, r2_adj_multi, mse_multi, rmse_multi, mae_multi = calcular_metricas(y, y_pred_multi, p=2)

print("====== Itens (c) e (d) ======")
print(f"R2 (Modelo Completo): {r2_multi:.4f}")
print(f"R2 Ajustado (Modelo Completo): {r2_adj_multi:.4f}\n")



X_simples = X_multi[:, 0].reshape(-1, 1) # Apenas a coluna da Corrente
beta_simples = ajustar_regressao(X_simples, y)
y_pred_simples = prever(X_simples, beta_simples)
r2_simp, r2_adj_simp, mse_simp, rmse_simp, mae_simp = calcular_metricas(y, y_pred_simples, p=1)

print("====== Item (e) ======")
print(f"R2 (Apenas Corrente): {r2_simp:.4f}")
print(f"R2 Ajustado (Apenas Corrente): {r2_adj_simp:.4f}\n")



beta_zero = ajustar_regressao(X_multi, y, usar_intercepto=False)
y_pred_zero = prever(X_multi, beta_zero, usar_intercepto=False)
ss_res_z = np.sum((y - y_pred_zero)**2)
ss_tot_z = np.sum((y - np.mean(y))**2)
r2_zero = 1 - (ss_res_z / ss_tot_z)
rmse_zero = np.sqrt(ss_res_z / len(y))

print("====== Item (f) ======")
print(f"R2 (Sem Intercepto): {r2_zero:.4f}")
print(f"RMSE (Sem Intercepto): {rmse_zero:.4f} vs RMSE (Com Intercepto): {rmse_multi:.4f}\n")



print("====== Item (h) ======")
print("Métricas do Modelo Completo (Corrente + Tempo):")
print(f"  MSE: {mse_multi:.4f} | RMSE: {rmse_multi:.4f} | MAE: {mae_multi:.4f}")
print("Métricas do Modelo Alternativo (Apenas Corrente):")
print(f"  MSE: {mse_simp:.4f} | RMSE: {rmse_simp:.4f} | MAE: {mae_simp:.4f}")