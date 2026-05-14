import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
SEQUENCE_LENGTH = 30 

def prepare_multi_input_data():
    print("--- Starting Phase 3 (Professional): Multi-Input Preparation ---")
    
    # 1. Load Data
    print("Loading Fused Data...")
    df = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    df['date'] = pd.to_datetime(df['date'])

    # 2. Filter for Store 1 (Pilot)
    print("Filtering for Store 1...")
    df = df[df['store_nbr'] == 1].copy()
    df = df.sort_values(['item_nbr', 'date'])

    # 3. Handle Categorical Data (The "Static" Stream)
    print("Encoding Item Families...")
    # We want to Embed 'family', so we need it to be numbers 0, 1, 2...
    le_family = LabelEncoder()
    df['family_encoded'] = le_family.fit_transform(df['family'].astype(str))
    
    # We also need to map 'item_nbr' to 0..N for embedding
    le_item = LabelEncoder()
    df['item_id_encoded'] = le_item.fit_transform(df['item_nbr'])
    
    # Save the number of unique items/families (needed for the Model layer size)
    n_families = len(le_family.classes_)
    n_items = len(le_item.classes_)
    print(f"Detected {n_items} unique items and {n_families} families.")

    # 4. Handle Time Series Data (The "Sequence" Stream)
    print("Scaling Time Series Features...")
    # These go into the LSTM
    seq_cols = ['unit_sales', 'onpromotion', 'dcoilwtico', 'day_of_week', 'month']
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    # We scale them so the LSTM converges faster
    scaled_seq_data = scaler.fit_transform(df[seq_cols])
    
    # Put scaled data back into dataframe to keep alignment
    df_seq = pd.DataFrame(scaled_seq_data, columns=seq_cols)
    # Add back the ID columns for loop logic
    df_seq['item_id_encoded'] = df['item_id_encoded'].values
    df_seq['family_encoded'] = df['family_encoded'].values

    # 5. SEQUENCE GENERATION (The complex part)
    print("Creating Multi-Input Sequences...")
    
    X_seq = []   # The 30-day history
    X_static = [] # The Item Family/ID (Repeated for alignment)
    y = []       # The Target
    
    # Loop through each item
    unique_items = df_seq['item_id_encoded'].unique()
    
    for item_code in unique_items:
        # Get data for this specific item
        item_df = df_seq[df_seq['item_id_encoded'] == item_code]
        item_data = item_df[seq_cols].values
        
        # Get the static features (they are the same for all rows of this item)
        # We just grab the first row's value
        static_family = item_df['family_encoded'].values[0]
        
        if len(item_data) < SEQUENCE_LENGTH:
            continue
            
        for i in range(SEQUENCE_LENGTH, len(item_data)):
            # Input A: 30 days of history
            X_seq.append(item_data[i-SEQUENCE_LENGTH:i])
            
            # Input B: The Static ID (We pass it as a list of 2 features: ItemID, FamilyID)
            # We add item_code (Specific) and static_family (Category)
            X_static.append([item_code, static_family])
            
            # Target: Next day sales
            y.append(item_data[i, 0])

    X_seq = np.array(X_seq)
    X_static = np.array(X_static)
    y = np.array(y)

    print(f"Sequencing Complete.")
    print(f"X_seq Shape: {X_seq.shape} (Time Series Input)")
    print(f"X_static Shape: {X_static.shape} (Embedding Input)")
    print(f"y Shape: {y.shape}")

    # 6. Save Everything
    np.save(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'), X_seq)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'), X_static)
    np.save(os.path.join(PROCESSED_DATA_DIR, 'y.npy'), y)
    
    # Save the vocab sizes for the model config
    with open(os.path.join(PROCESSED_DATA_DIR, 'vocab_sizes.txt'), 'w') as f:
        f.write(f"{n_items},{n_families}")
        
    print("SUCCESS: Multi-Input Data Ready.")

if __name__ == "__main__":
    prepare_multi_input_data()