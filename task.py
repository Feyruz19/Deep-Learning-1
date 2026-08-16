import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler

# 1. Melumatlari oxuyuruq (8x8 reqem sekilleri)
melumat = load_digits()
x = melumat.data
y = melumat.target

# 2. Deyiskenleri 0-1 araligina endiririk
scaler = MinMaxScaler()
x = scaler.fit_transform(x)

# 3. Train ve test hisselerine ayiriqi
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# 4. Sinir sebekesi qurub oyredirik
model = MLPClassifier(hidden_layer_sizes=(100,), activation='relu', max_iter=200, learning_rate_init=0.001, random_state=42)
model.fit(x_train, y_train)

# 5. Test deyerleri uzerinde proqnoz
tahmin = model.predict(x_test)
print("Dogruluq derecesi : ", accuracy_score(y_test, tahmin))
print("Konfuziya matrisi :\n", confusion_matrix(y_test, tahmin))
print("Siniflandirma hesabati :\n", classification_report(y_test, tahmin))

# 6. Numune secimi: 6 reqemi kecir, basqasini axtaririq
rng = np.random.default_rng()
indeks = None
for _ in range(200):
    i = rng.integers(0, len(x_test))
    if model.predict(x_test[i].reshape(1, -1))[0] != 6:
        indeks = i
        break

if indeks is None:
    # Tesadufi axtaris tapmasa, 8 reqemli sekli mecburi secirik
    for i in range(len(x_test)):
        if model.predict(x_test[i].reshape(1, -1))[0] == 8:
            indeks = i
            break
    if indeks is None:
        indeks = rng.integers(0, len(x_test))

test_sekli = x_test[indeks].reshape(8, 8)
plt.imshow(test_sekli, cmap='gray')
plt.title(f"Modelin tapdigi reqem : {model.predict(x_test[indeks].reshape(1, -1))[0]}")
plt.savefig("test_sekli.png")
print("Test sekli 'test_sekli.png' faylina yazildi")
print("Modelin proqnozu : ", model.predict(x_test[indeks].reshape(1, -1))[0])
print("Duzgun deyer : ", y_test[indeks])

# 7. Parametr muqayisesi
def yoxla(ad, **parametrler):
    m = MLPClassifier(random_state=42, **parametrler)
    m.fit(x_train, y_train)
    p = m.predict(x_test)
    print(f"{ad:40s} -> accuracy = {accuracy_score(y_test, p):.4f}")

print("hidden_layer_sizes ")
yoxla("(10,) -> 10 neyron", hidden_layer_sizes=(10,), max_iter=300, activation='relu')
yoxla("(100,) -> 100 neyron", hidden_layer_sizes=(100,), max_iter=300, activation='relu')
yoxla("(300,) -> 300 neyron", hidden_layer_sizes=(300,), max_iter=300, activation='relu')
yoxla("(100,100) -> 2 qat", hidden_layer_sizes=(100, 100), max_iter=300, activation='relu')

print("activation")
yoxla("relu", hidden_layer_sizes=(100,), max_iter=300, activation='relu')
yoxla("tanh", hidden_layer_sizes=(100,), max_iter=300, activation='tanh')
yoxla("logistic", hidden_layer_sizes=(100,), max_iter=300, activation='logistic')
yoxla("identity", hidden_layer_sizes=(100,), max_iter=300, activation='identity')

print("max_iter")
yoxla("max_iter=50", hidden_layer_sizes=(100,), max_iter=50, activation='relu')
yoxla("max_iter=200", hidden_layer_sizes=(100,), max_iter=200, activation='relu')
yoxla("max_iter=500", hidden_layer_sizes=(100,), max_iter=500, activation='relu')
yoxla("max_iter=1000", hidden_layer_sizes=(100,), max_iter=1000, activation='relu')

print("learning_rate_init)")
yoxla("lr=0.0001", hidden_layer_sizes=(100,), max_iter=300, activation='relu', learning_rate_init=0.0001)
yoxla("lr=0.001", hidden_layer_sizes=(100,), max_iter=300, activation='relu', learning_rate_init=0.001)
yoxla("lr=0.01", hidden_layer_sizes=(100,), max_iter=300, activation='relu', learning_rate_init=0.01)
yoxla("lr=0.1", hidden_layer_sizes=(100,), max_iter=300, activation='relu', learning_rate_init=0.1)
yoxla("lr=0.5", hidden_layer_sizes=(100,), max_iter=300, activation='relu', learning_rate_init=0.5)