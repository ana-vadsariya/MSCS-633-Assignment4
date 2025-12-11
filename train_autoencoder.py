from pyod.models.auto_encoder import AutoEncoder

def train_ae(X_train):
    model = AutoEncoder(
        hidden_neuron_list=[64, 32, 32, 64],
        batch_size=256,
        contamination=0.001,
        random_state=42
    )

    model.fit(X_train)

    return model
