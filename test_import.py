# filepath: d:\ASAP\ASAP\test_import.py
try:
    from humanoidverse.agents.td3.td3 import TD3
    print("SUCCESS: Successfully imported TD3 class.")
except ImportError as e:
    print(f"ERROR: Failed to import TD3 class.")
    print(f"ImportError: {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")