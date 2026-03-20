from sub_bank import SubBank
from central_bank import CentralBank

print("🚀 Starting Federated Training...")

# ==============================
# CREATE BANKS
# ==============================
bankA = SubBank("BankA", "bank_A/data.csv")
bankB = SubBank("BankB", "bank_B/data.csv")
bankC = SubBank("BankC", "bank_C/data.csv")

banks = [bankA, bankB, bankC]

# Central server
central = CentralBank()

# Number of rounds
ROUNDS = 5

# Global weights
global_coef = None
global_intercept = None

# ==============================
# FEDERATED TRAINING LOOP
# ==============================
for r in range(ROUNDS):
    print(f"\n=== ROUND {r+1} ===")

    weights = []

    for bank in banks:
        # Send global weights to banks
        if global_coef is not None:
            bank.set_weights(global_coef, global_intercept)

        # Train locally
        bank.train()

        # Send weights back
        weights.append(bank.get_weights())

    # Aggregate at central bank
    global_coef, global_intercept = central.aggregate(weights)

# ==============================
# SAVE FINAL GLOBAL MODEL
# ==============================

# Put global model into BankA and save
bankA.set_weights(global_coef, global_intercept)
bankA.save_model()

print("\n🎉 Federated Training Complete")
print("💾 Model saved as BankA_model.pkl")