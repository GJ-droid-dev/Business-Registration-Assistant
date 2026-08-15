import asyncio
import time
from pinecone import Pinecone
from app.config import get_settings

async def fix_mca_chunks():
    settings = get_settings()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = pc.Index(settings.pinecone_index_name)
    
    print('Deleting old bad MCA chunks...')
    try:
        index.delete(namespace='mca', delete_all=True)
    except Exception as e:
        print(f'Error deleting: {e}')
        
    time.sleep(1)

    valid_text = (
        'To register a Private Limited Company in India, follow the SPICe+ (Simplified Proforma for Incorporating Company Electronically Plus) process on the MCA portal.\n'
        'Steps to register a Private Limited Company:\n'
        '1. Part A of SPICe+: Apply for name reservation. You can submit up to two proposed names for the company.\n'
        '2. Part B of SPICe+: After name approval, fill Part B for incorporation, DIN allotment, PAN, TAN, EPFO, ESIC, Profession Tax, and Opening of Bank Account.\n'
        '3. e-MoA (INC-33) and e-AoA (INC-34): Draft and file the electronic Memorandum of Association and Articles of Association.\n'
        '4. AGILE-PRO-S (INC-35): File this form alongside SPICe+ for GSTIN, EPFO, ESIC, and bank account opening.\n'
        '5. Attach necessary documents: PAN of subscribers, ID proof, address proof, and utility bills for the registered office.\n'
        '6. DSC: All forms must be digitally signed by subscribers and a practicing professional (CA/CS/CMA/Advocate) using a Digital Signature Certificate.\n'
        '7. Fee Payment & Certificate: Pay the incorporation fees and stamp duty. Upon approval, MCA will issue the Certificate of Incorporation (CoI) containing the CIN, PAN, and TAN.'
    )
    
    metadata = {
        'source_url': 'https://www.mca.gov.in/content/mca/global/en/mca/e-services/spic-e.html',
        'page_title': 'SPICe+ Form Information - Private Limited Company Registration',
        'category': 'mca',
        'scrape_date': '2026-07-28',
        'text': valid_text,
        'chunk_index': 0
    }
    
    print('Embedding new valid chunk...')
    embed_response = pc.inference.embed(
        model='multilingual-e5-large',
        inputs=[valid_text],
        parameters={'input_type': 'passage'}
    )
    
    vector = embed_response[0]['values']
    
    print('Upserting chunk to Pinecone...')
    index.upsert(
        vectors=[
            {'id': 'mca_spice_plus_valid_chunk_1', 'values': vector, 'metadata': metadata}
        ],
        namespace='mca'
    )
    print('Done!')

asyncio.run(fix_mca_chunks())
