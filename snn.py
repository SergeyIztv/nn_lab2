import torch
import torch.nn as nn
import snntorch as snn
import snntorch.functional as SF
from snntorch import surrogate
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np

batch_size = 64
num_epochs = 10
num_steps = 100
beta = 0.95
spike_grad = surrogate.fast_sigmoid(slope=25)  # более крутой градиент

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Параметры для бинарных паттернов
input_size = 100
num_classes = 4
num_samples = 5000



def generate_simple_patterns(n_samples, input_size, n_classes, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    patterns = []
    labels = []
    samples_per_class = n_samples // n_classes

    base_patterns = []

    # Класс 0: все нули
    base0 = torch.zeros(input_size)
    base_patterns.append(base0)

    # Класс 1: все единицы
    base1 = torch.ones(input_size)
    base_patterns.append(base1)

    # Класс 2: левая половина 1, правая 0
    base2 = torch.zeros(input_size)
    base2[:input_size // 2] = 1
    base_patterns.append(base2)

    # Класс 3: правая половина 1, левая 0
    base3 = torch.zeros(input_size)
    base3[input_size // 2:] = 1
    base_patterns.append(base3)

    # Генерируем примеры с небольшим шумом
    noise_level = 0.3  # маленький шум для начала

    for class_id in range(n_classes):
        base = base_patterns[class_id]
        for _ in range(samples_per_class):
            # Добавляем немного шума
            noise = (torch.rand(input_size) < noise_level).float()
            pattern = torch.abs(base - noise)
            patterns.append(pattern)
            labels.append(class_id)

    patterns = torch.stack(patterns)
    labels = torch.tensor(labels)

    # Перемешиваем
    perm = torch.randperm(len(patterns))
    patterns = patterns[perm]
    labels = labels[perm]

    return patterns, labels, base_patterns


print("Генерируем паттерны...")
X, y, base_patterns = generate_simple_patterns(num_samples, input_size, num_classes)

# Разделяем на train/val/test
train_split = int(0.7 * len(X))
val_split = int(0.85 * len(X))

X_train, X_val, X_test = X[:train_split], X[train_split:val_split], X[val_split:]
y_train, y_val, y_test = y[:train_split], y[train_split:val_split], y[val_split:]

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"\nДанные сгенерированы:")
print(f"  Всего примеров: {len(X)}")
print(f"  Обучающих: {len(X_train)}")
print(f"  Валидационных: {len(X_val)}")
print(f"  Тестовых: {len(X_test)}")


# Визуализируем базовые паттерны
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for i in range(4):
    axes[i].imshow(
        base_patterns[i].reshape(10, 10),
        cmap='binary',
        aspect='auto',
        vmin = 0,
        vmax = 1,
        interpolation='nearest'
    )
    axes[i].set_title(f"Класс {i}")
    axes[i].axis('off')
plt.suptitle("Базовые паттерны классов")
plt.tight_layout()
plt.show()


class SNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(input_size, 256)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad, threshold=1.0, reset_mechanism="subtract")

        self.fc2 = nn.Linear(256, num_classes)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad, threshold=1.0, reset_mechanism="subtract", output=True)

        self.apply(self._init_weights)

        self.weight_history_fc1 = []
        self.weight_history_fc2 = []

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0)

    def record_weights(self):
        """Записывает текущие веса в историю"""
        self.weight_history_fc1.append(self.fc1.weight.detach().cpu().clone().numpy())
        self.weight_history_fc2.append(self.fc2.weight.detach().cpu().clone().numpy())

    def forward(self, x):
        spk1, _ = self.lif1(self.fc1(x))
        spk2, mem2 = self.lif2(self.fc2(spk1))

        return spk2, mem2


model = SNN().to(device)
print(f"\nКоличество параметров: {sum(p.numel() for p in model.parameters())}")


def forward_pass(model, data, num_steps):
    spk_rec = []
    mem_rec = []

    for step in range(num_steps):
        spk, mem = model(data)
        spk_rec.append(spk)
        mem_rec.append(mem)

    return torch.stack(spk_rec), torch.stack(mem_rec)


optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)  # меньший learning rate
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
loss_fn = SF.ce_count_loss()  # Cross-entropy лучше для классификации

print("\nНачинаем обучение...")
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

best_val_acc = 0
patience = 10
patience_counter = 0

for epoch in range(num_epochs):
    model.record_weights()

    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0

    for data, targets in train_loader:
        data, targets = data.to(device), targets.to(device)

        for layer in model.modules():
            if isinstance(layer, snn.Leaky):
                layer.reset_mem()

        spk_rec, _ = forward_pass(model, data, num_steps)
        loss_val = loss_fn(spk_rec, targets)

        optimizer.zero_grad()
        loss_val.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        spike_sum = spk_rec.sum(dim=0)
        predicted = spike_sum.argmax(dim=1)
        train_correct += (predicted == targets).sum().item()
        train_total += targets.size(0)
        train_loss += loss_val.item()

    # Validation
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for data, targets in val_loader:
            data, targets = data.to(device), targets.to(device)

            for layer in model.modules():
                if isinstance(layer, snn.Leaky):
                    layer.reset_mem()

            spk_rec, _ = forward_pass(model, data, num_steps)
            loss_val = loss_fn(spk_rec, targets)

            spike_sum = spk_rec.sum(dim=0)
            predicted = spike_sum.argmax(dim=1)
            val_correct += (predicted == targets).sum().item()
            val_total += targets.size(0)
            val_loss += loss_val.item()

    train_acc = train_correct / train_total
    val_acc = val_correct / val_total
    train_loss_epoch = train_loss / len(train_loader)
    val_loss_epoch = val_loss / len(val_loader)

    train_losses.append(train_loss_epoch)
    train_accuracies.append(train_acc)
    val_losses.append(val_loss_epoch)
    val_accuracies.append(val_acc)

    scheduler.step(val_loss_epoch)

    print(
        f"Epoch {epoch:2d}: Train Loss: {train_loss_epoch:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss_epoch:.4f}, Val Acc: {val_acc:.4f}")

    # Early stopping
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        # Сохраняем лучшую модель
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Ранняя остановка на эпохе {epoch}")
            break

# Загружаем лучшую модель
model.load_state_dict(torch.load('best_model.pth'))

print("\nТестирование лучшей модели...")
model.eval()
test_correct = 0
test_total = 0
class_correct = [0] * num_classes
class_total = [0] * num_classes

with torch.no_grad():
    for data, targets in test_loader:
        data, targets = data.to(device), targets.to(device)

        for layer in model.modules():
            if isinstance(layer, snn.Leaky):
                layer.reset_mem()

        spk_rec, _ = forward_pass(model, data, num_steps)
        spike_sum = spk_rec.sum(dim=0)
        predicted = spike_sum.argmax(dim=1)

        test_correct += (predicted == targets).sum().item()
        test_total += targets.size(0)

        # По классам
        for i in range(num_classes):
            mask = targets == i
            class_total[i] += mask.sum().item()
            class_correct[i] += ((predicted == i) & mask).sum().item()

test_accuracy = test_correct / test_total
print(f"Точность на тесте: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
for i in range(num_classes):
    if class_total[i] > 0:
        print(f"  Класс {i}: {class_correct[i]}/{class_total[i]} = {class_correct[i] / class_total[i] * 100:.1f}%")

plt.figure(figsize=(20, 10))

# Графики обучения (2x3)
plt.subplot(2, 4, 1)
plt.plot(train_losses, label='Train', marker='o')
plt.plot(val_losses, label='Validation', marker='s')
plt.title("Loss по эпохам")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.subplot(2, 4, 2)
plt.plot(train_accuracies, label='Train', marker='o')
plt.plot(val_accuracies, label='Validation', marker='s')
plt.title("Точность по эпохам")
plt.xlabel("Эпоха")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.ylim(0, 1.05)

plt.subplot(2, 4, 3)
if len(model.weight_history_fc1) > 0:
    weights_history = np.array(model.weight_history_fc1)

    # Выбираем 10 случайных весов
    np.random.seed(42)  # для воспроизводимости
    n_weights = weights_history.shape[1]
    if len(weights_history.shape) == 3:
        n_samples = min(10, weights_history.shape[1] * weights_history.shape[2])
        indices = np.random.choice(weights_history.shape[1] * weights_history.shape[2],
                                   size=min(10, n_samples), replace=False)

        for idx in indices:
            neuron_idx = idx // weights_history.shape[2]
            input_idx = idx % weights_history.shape[2]
            weight_values = weights_history[:, neuron_idx, input_idx]
            plt.plot(weight_values, alpha=0.7, linewidth=1.5)
    else:
        for i in range(min(10, weights_history.shape[1])):
            plt.plot(weights_history[:, i], alpha=0.7, linewidth=1.5)

    plt.title("Изменение случайных весов (входной слой)")
    plt.xlabel("Эпоха")
    plt.ylabel("Вес")
    plt.grid(True)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.3)

    plt.subplot(2, 4, 4)
    if len(model.weight_history_fc1) > 0:
        final_weights = model.weight_history_fc1[-1].flatten()
        plt.hist(final_weights, bins=50, alpha=0.7, color='blue', edgecolor='black')
        plt.title("Распределение весов (финал)")
        plt.xlabel("Вес")
        plt.ylabel("Частота")
        plt.grid(True, alpha=0.3)

        mean_w = np.mean(final_weights)
        std_w = np.std(final_weights)
        plt.axvline(mean_w, color='red', linestyle='--', label=f'Среднее: {mean_w:.3f}')
        plt.legend()

# Анализ одного примера
model.eval()
example_data, example_target = next(iter(test_loader))
example_data = example_data[:1].to(device)
example_target = example_target[:1].to(device)

for layer in model.modules():
    if isinstance(layer, snn.Leaky):
        layer.reset_mem()

spk_rec, mem_rec = forward_pass(model, example_data, num_steps)

plt.subplot(2, 4, 5)
spk_np = spk_rec[:, 0, :].cpu().detach().numpy()
spike_times, spike_neurons = np.where(spk_np > 0)
plt.scatter(spike_times, spike_neurons, s=10, c='red', alpha=0.7)
plt.title(f"Выходной слой (истинный класс: {example_target.item()})")
plt.xlabel("Время")
plt.ylabel("Нейрон")
plt.yticks(range(num_classes))
plt.grid(True)

plt.subplot(2, 4, 6)
mem_np = mem_rec[:, 0, :].cpu().detach().numpy()
for i in range(num_classes):
    plt.plot(mem_np[:, i], label=f'класс {i}', alpha=0.7, linewidth=1)
plt.title("Мембранный потенциал")
plt.xlabel("Время")
plt.ylabel("Потенциал")
plt.legend(loc='upper right', fontsize=8)
plt.grid(True)

plt.subplot(2, 4, 7)
spike_counts = spk_np.sum(axis=0)
plt.bar(range(num_classes), spike_counts)
plt.title("Сумма спайков по классам")
plt.xlabel("Класс")
plt.ylabel("Количество")
plt.xticks(range(num_classes))

plt.subplot(2, 4, 8)
pattern = example_data[0].cpu().reshape(10, 10).numpy()
plt.imshow(pattern, cmap='binary', aspect='auto')
plt.title(f"Паттерн (истина: {example_target.item()})")
plt.axis('off')



plt.tight_layout()
plt.show()

print("\n" + "=" * 50)
print("ПРОВЕРКА СТАБИЛЬНОСТИ ВЕСОВ")
print("=" * 50)
if len(model.weight_history_fc1) > 1:
    first_weights = model.weight_history_fc1[0].flatten()
    last_weights = model.weight_history_fc1[-1].flatten()

    print(f"Диапазон в начале: [{first_weights.min():.3f}, {first_weights.max():.3f}]")
    print(f"Диапазон в конце: [{last_weights.min():.3f}, {last_weights.max():.3f}]")
    print(f"Среднее в начале: {first_weights.mean():.3f} ± {first_weights.std():.3f}")
    print(f"Среднее в конце: {last_weights.mean():.3f} ± {last_weights.std():.3f}")

    if abs(last_weights.max()) < 5 and abs(last_weights.min()) < 5:
        print("✅ Веса стабильны и не уходят в бесконечность")
    else:
        print("⚠️ Есть риск взрывного роста весов")