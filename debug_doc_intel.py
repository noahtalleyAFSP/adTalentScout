import os
import sys
import asyncio
from azure.core.credentials import AzureKeyCredential
from azure.ai.formrecognizer import DocumentAnalysisClient

# Import your environment setup
sys.path.append(os.getcwd())
from src.cobrapy.models.environment import CobraEnvironment

# --- CONFIGURATION ---
TARGET_PDF = r"C:\Users\Admin\Desktop\support partners\Q4\19th_and_park\adTalentScout\POC_Director_Library\dir_01_alexandraMartinez\alexandraMartinezResume.pdf"

def print_header(msg):
    print(f"\n{'='*60}\n{msg}\n{'='*60}")

async def run_debug():
    print_header("AZURE DOCUMENT INTELLIGENCE DEBUGGER")

    # 1. LOAD ENVIRONMENT
    print("[1/4] Loading Environment Variables...")
    
    endpoint = None
    key = None

    try:
        # Initialize your environment to load the .env file
        env = CobraEnvironment()
        
        # METHOD A: Get Endpoint (This was working for you)
        if env.doc_intel:
            endpoint = env.doc_intel.endpoint
            
            # METHOD B: Try to get Key from object, strictly handling the attribute error
            # We try 'key', 'api_key', and 'subscription_key'
            if hasattr(env.doc_intel, 'key'):
                key = env.doc_intel.key
            elif hasattr(env.doc_intel, 'api_key'):
                key = env.doc_intel.api_key
            
            # Handle SecretStr if using Pydantic
            if hasattr(key, 'get_secret_value'):
                key = key.get_secret_value()

        # METHOD C: FALLBACK - Get directly from OS Environment
        # This guarantees it works if the .env is loaded
        if not endpoint:
            endpoint = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
        if not key:
            key = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")

        if not endpoint or not key:
            print(f" [FAIL] Missing config. Endpoint found: {bool(endpoint)}, Key found: {bool(key)}")
            return
            
        print(f" [PASS] Endpoint: {endpoint}")
        print(f" [PASS] Key Loaded: {'*' * 4}{key[-4:] if key else 'None'}")
        
    except Exception as e:
        print(f" [FAIL] Could not load environment: {e}")
        return

    # 2. VERIFY FILE
    print("\n[2/4] Verifying Target File...")
    print(f" Target: {TARGET_PDF}")
    
    if not os.path.exists(TARGET_PDF):
        print(" [FAIL] File does not exist at path!")
        return
    
    file_size = os.path.getsize(TARGET_PDF)
    print(f" [PASS] File found. Size: {file_size} bytes")

    # 3. INITIALIZE CLIENT (RAW SDK)
    print("\n[3/4] Initializing Azure SDK Client...")
    try:
        client = DocumentAnalysisClient(
            endpoint=endpoint, 
            credential=AzureKeyCredential(key)
        )
        print(" [PASS] Client initialized.")
    except Exception as e:
        print(f" [FAIL] Client init failed: {e}")
        return

    # 4. SEND REQUEST
    print("\n[4/4] Sending Request to Azure...")
    try:
        with open(TARGET_PDF, "rb") as f:
            poller = client.begin_analyze_document(
                model_id="prebuilt-read", 
                document=f
            )
        print(" [INFO] Request sent. Waiting for result (polling)...")
        
        result = poller.result()
        
        print("\n" + "="*20 + " RESULTS " + "="*20)
        print(f" [PASS] Status: Succeeded")
        print(f" [INFO] Pages Analyzed: {len(result.pages)}")
        if hasattr(result, 'content'):
            print(f" [INFO] Content Preview: {result.content[:100]}...")
        print("="*49)

    except Exception as e:
        print("\n" + "!"*20 + " API ERROR " + "!"*20)
        print(f"Error Type: {type(e).__name__}")
        print(f"Error Message: {e}")
        print("!"*51)

if __name__ == "__main__":
    asyncio.run(run_debug())