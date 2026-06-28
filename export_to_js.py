import json
import numpy as np
import joblib

def main():
    # 1. Load the json model
    with open("yawn_detector.json", "r") as f:
        model_data = json.load(f)
        
    trees = model_data['learner']['gradient_booster']['model']['trees']
    
    # Extract only necessary data for inference
    compact_trees = []
    for tree in trees:
        compact_trees.append({
            "left_children": tree["left_children"],
            "right_children": tree["right_children"],
            "split_indices": tree["split_indices"],
            "split_conditions": tree["split_conditions"],
            "base_weights": tree["base_weights"]
        })
        
    # 2. Re-create prediction logic in Python to verify
    def predict_js_equivalent(features):
        margin = 0.0
        for tree in compact_trees:
            node = 0
            while True:
                left = tree["left_children"][node]
                right = tree["right_children"][node]
                if left == -1 and right == -1:
                    margin += tree["base_weights"][node]
                    break
                val = features[tree["split_indices"][node]]
                if val < tree["split_conditions"][node]:
                    node = left
                else:
                    node = right
        return 1.0 / (1.0 + np.exp(-margin))

    # 3. Load sklearn XGBoost model to compare predictions
    xgb_model = joblib.load("yawn_detector.joblib")
    
    # Generate some random tests
    print("Verifying JS prediction logic against Python XGBoost model...")
    np.random.seed(42)
    success = True
    for i in range(100):
        # Generate random feature vector in range of normal EAR/MAR values
        # EAR: mean 0.15 - 0.40, MAR: mean 0.10 - 0.60
        test_features = np.array([
            np.random.uniform(0.15, 0.35), # ear_mean
            np.random.uniform(0.01, 0.05), # ear_std
            np.random.uniform(0.10, 0.25), # ear_min
            np.random.uniform(0.20, 0.40), # ear_max
            np.random.uniform(0.10, 0.55), # mar_mean
            np.random.uniform(0.01, 0.15), # mar_std
            np.random.uniform(0.05, 0.25), # mar_min
            np.random.uniform(0.20, 0.70)  # mar_max
        ])
        
        py_prob = xgb_model.predict_proba(test_features.reshape(1, -1))[0][1]
        js_prob = predict_js_equivalent(test_features)
        
        if not np.allclose(py_prob, js_prob, atol=1e-5):
            print(f"Mismatch at index {i}!")
            print(f"Features: {test_features}")
            print(f"Python prob: {py_prob}, JS equivalent prob: {js_prob}")
            success = False
            break
            
    if success:
        print("Success! JS equivalent logic matches Python XGBoost model predictions 100%.")
        
        # Write to JavaScript file
        js_content = f"""// Yawning Detector XGBoost Model (150 trees)
// Generated automatically from yawn_detector.joblib

const YAWN_MODEL_TREES = {json.dumps(compact_trees, indent=2)};

/**
 * Predicts the probability of yawning based on rolling window EAR and MAR statistics.
 * @param {{number[]}} features - Array of 8 features:
 *   0: ear_mean, 1: ear_std, 2: ear_min, 3: ear_max,
 *   4: mar_mean, 5: mar_std, 6: mar_min, 7: mar_max
 * @returns {{number}} Yawning probability (0.0 to 1.0)
 */
function predictYawning(features) {{
    let margin = 0.0;
    const numTrees = YAWN_MODEL_TREES.length;
    for (let i = 0; i < numTrees; i++) {{
        const tree = YAWN_MODEL_TREES[i];
        let node = 0;
        while (true) {{
            const left = tree.left_children[node];
            const right = tree.right_children[node];
            if (left === -1 && right === -1) {{
                margin += tree.base_weights[node];
                break;
            }}
            const val = features[tree.split_indices[node]];
            if (val < tree.split_conditions[node]) {{
                node = left;
            }} else {{
                node = right;
            }}
        }}
    }}
    return 1.0 / (1.0 + Math.exp(-margin));
}}

// Export if running in Node, otherwise expose to window
if (typeof module !== 'undefined' && module.exports) {{
    module.exports = {{ predictYawning }};
}} else {{
    window.predictYawning = predictYawning;
}}
"""
        with open("yawn_model.js", "w") as js_file:
            js_file.write(js_content)
        print("Successfully exported model to 'yawn_model.js'.")
    else:
        print("Export aborted due to validation failure.")

if __name__ == "__main__":
    main()
