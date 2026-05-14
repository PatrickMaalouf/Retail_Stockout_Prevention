import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Embedding, Concatenate, Flatten, Lambda

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
if not os.path.exists(MODELS_DIR): os.makedirs(MODELS_DIR)

def train_professional_model():
    print("--- Starting Phase 4: Time-Based Training & Evaluation ---")
    
    # 1. Load Data
    print("Loading data...")
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))
    
    with open(os.path.join(PROCESSED_DATA_DIR, 'vocab_sizes.txt'), 'r') as f:
        n_items, n_families = map(int, f.read().split(','))
    
    # 2. TIME-BASED SPLIT
    split_index = int(len(y) * 0.80)
    print(f"Splitting data at index {split_index} (Time-Based)...")

    # Train Sets (Past)
    X_seq_train = X_seq[:split_index]
    X_static_train = X_static[:split_index]
    y_train = y[:split_index]

    # Test Sets (Future)
    X_seq_test = X_seq[split_index:]
    X_static_test = X_static[split_index:]
    y_test = y[split_index:]
    
    print(f"Training Samples: {len(y_train)} | Testing Samples: {len(y_test)}")

    # 3. Build Model (Ferrari Architecture)
    print("Building Multi-Input Architecture...")
    
    # Branch A: Sequence Input
    input_seq = Input(shape=(30, 5), name='Time_Series_Input')
    lstm_out = LSTM(64, activation='relu', return_sequences=False)(input_seq)
    
    # Branch B: Static Input
    input_static = Input(shape=(2,), name='Static_Input') 
    
    # FIX: Use Lambda layers for slicing (Resolves the ValueError)
    # We slice x[:, 0:1] to keep it as a 2D column vector
    item_input = Lambda(lambda x: x[:, 0:1], name='Slice_Item')(input_static)
    family_input = Lambda(lambda x: x[:, 1:2], name='Slice_Family')(input_static)
    
    # Embeddings
    embed_item = Embedding(input_dim=n_items + 1, output_dim=10)(item_input)
    embed_item = Flatten()(embed_item)
    
    embed_family = Embedding(input_dim=n_families + 1, output_dim=5)(family_input)
    embed_family = Flatten()(embed_family)
    
    # Fusion
    merged = Concatenate()([lstm_out, embed_item, embed_family])
    
    # Decision Layers
    dense_1 = Dense(64, activation='relu')(merged)
    dropout_1 = Dropout(0.2)(dense_1)
    dense_2 = Dense(32, activation='relu')(dropout_1)
    
    # Output
    output = Dense(1, name='Sales_Prediction')(dense_2)
    
    model = Model(inputs=[input_seq, input_static], outputs=output)
    
    # COMPILE with MAE
    model.compile(optimizer='adam', loss='mae') 
    
    # 4. Train
    print("Starting Training...")
    history = model.fit(
        [X_seq_train, X_static_train], y_train,
        epochs=3, 
        batch_size=64,
        validation_data=([X_seq_test, X_static_test], y_test),
        verbose=1
    )
    
    # 5. Save Model
    model.save(os.path.join(MODELS_DIR, 'final_model_mae.keras'))
    
    # 6. STOCKOUT SIMULATION
    print("\n--- Running Stockout Simulation on Test Data ---")
    
    predictions = model.predict([X_seq_test, X_static_test])
    
    print(f"{'Real Demand':<15} | {'Predicted':<15} | {'Status'}")
    print("-" * 50)
    
    stockout_alerts = 0
    
    for i in range(20): # Check first 20 days
        real_demand = y_test[i]
        pred_demand = predictions[i][0]
        
        status = "OK"
        # If real demand is significantly higher than predicted, we risked a stockout
        if real_demand > pred_demand:
            status = "STOCKOUT ALERT"
            stockout_alerts += 1
            
        print(f"{real_demand:.4f}          | {pred_demand:.4f}          | {status}")

    print("-" * 50)
    print("Note: Values are scaled (0-1).")

if __name__ == "__main__":
    train_professional_model()