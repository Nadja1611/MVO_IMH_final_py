# -*- coding: utf-8 -*-
"""
Created on Tue Oct 29 12:59:07 2024

@author: A0067501
"""
import os
from pydicom.dataset import Dataset
from pynetdicom import AE, evt, build_role, debug_logger
from pynetdicom.sop_class import (
    PatientRootQueryRetrieveInformationModelGet,
    PatientRootQueryRetrieveInformationModelFind,
    MRImageStorage
)


def create_table(data, task = "paper"):
    if task == "paper":
        my_data={}
        my_data["Nummer"]=[]
        my_data["Name"]=[]
        my_data["Vorname"]=[]
        my_data["Geburtsdatum"]=[]
        my_data["MRT_Datum_BL"]=[]
        my_data["Troponin_max"]=[]
        my_data["Ck_max"]=[]
        my_data["NT-pro-BNP_max"]=[]
        my_data["LVEF_MR_BL"]=[]
        my_data["LE_volumen_cm³_BL"]=[]
        my_data["MVO_volumen _cm³_BL"]=[]
        my_data["MRT_Datum_4FU"] =[]
        my_data["LE_volumen_cm³_4FU"]=[]
        my_data["MRT_Datum_12FU"] =[]
        my_data["LE_volumen_cm³_12FU"]=[]
        
        for i in range(len(data)):
            patient= data.iloc[i]
            if patient["MRT_BL_gelaufen"]==1:
                my_data["Nummer"].append(patient["Laufnummer"])
                my_data["Name"].append(patient["Name"])
                my_data["Vorname"].append(patient["Vorname"])
                my_data["Geburtsdatum"].append(patient["Geburtsdatum"])
                my_data["MRT_Datum_BL"].append(patient["MRT_BL_am"])
                my_data["Troponin_max"].append(patient["Troponin_T_peak"])
                my_data["Ck_max"].append(patient["Ckmax"])
                my_data["NT-pro-BNP_max"].append(patient["NT-pro-BNP_max_BL"])
                my_data["LVEF_MR_BL"].append(patient["LVEF_MR_BL"])
                my_data["LE_volumen_cm³_BL"].append(patient["LE_volumen_cm³_BL"])
                my_data["MVO_volumen _cm³_BL"].append(patient["Late_MVO_Area_cm³"]) 
                my_data["MRT_Datum_4FU"].append(patient["4-mo_Followup_am_=_EDTA_4FU_Zeitpunkt_oder_Kontaktzeitpunkt"]) 
                my_data["LE_volumen_cm³_4FU"].append(patient["LE_volumen_cm³_4FU"])
                my_data["MRT_Datum_12FU"].append(patient["12-mo_FU_am_(rot=keinFU,_gelb=MRT-FU,_rosa=PWV-FU,_"]) 
                my_data["LE_volumen_cm³_12FU"].append(patient["LE_volumen_cm³_12FU"])  
        return my_data
    
    elif task == "entropy":
        my_data={}
        my_data["Nummer"]=[]
        my_data["Name"]=[]
        my_data["Vorname"]=[]
        my_data["Geburtsdatum"]=[]
        my_data["MRT_Datum_BL"]=[]
        for i in range(len(data)):
            patient= data.iloc[i]
            if patient["MRT_BL_gelaufen"]==1:
                my_data["Nummer"].append(patient["Laufnummer"])
                my_data["Name"].append(patient["Name"])
                my_data["Vorname"].append(patient["Vorname"])
                my_data["Geburtsdatum"].append(patient["Geburtsdatum"])
                my_data["MRT_Datum_BL"].append(patient["MRT_BL_am"])
        return my_data
    else:
        print("specify correct task!")
        
# Implement the handler for evt.EVT_C_STORE
def handle_store(event, storage_dir):
    """Handle a C-STORE request event."""
    try:
        os.makedirs(storage_dir, exist_ok=True)
    except:
        # Unable to create output dir, return failure status
        return 0xC001
    ds = event.dataset
    ds.file_meta = event.file_meta
    fname = os.path.join(storage_dir, ds.SOPInstanceUID)
    # Save the dataset using the SOP Instance UID as the filename
    ds.save_as(fname, write_like_original=False)

    # Return a 'Success' status
    return 0x0000



def download(df, save_path, examination):
    if not os.path.exists(os.path.join(save_path, examination, 'raw_dicoms')):
        os.makedirs(os.path.join(save_path, examination, 'raw_dicoms'))
    debug_logger()
    # Initialise the Application Entity
    ae = AE()
    # Add the requested presentation contexts (QR SCU) get and find
    ae.add_requested_context(PatientRootQueryRetrieveInformationModelFind)
    ae.add_requested_context(PatientRootQueryRetrieveInformationModelGet)
    # Add the requested presentation context (Storage SCP)
    ae.add_requested_context(MRImageStorage)
    # Create an SCP/SCU Role Selection Negotiation item for CT Image Storage
    role = build_role(MRImageStorage, scp_role=True)
    
        
    for i in range(len(df)):
        patient=df.iloc[i]
        #download only if not already downloaded before
        if not os.path.exists(os.path.join(save_path, examination,'raw_dicoms', 'Patient_'+str(int(patient["Nummer"])))):
            # Create our Identifier (query) dataset
            ds = Dataset()
            ds.QueryRetrieveLevel = 'SERIES'
            patientname= patient["Name"].rstrip()+"^"+patient["Vorname"].rstrip()
            ds.PatientName = patientname
            ds.Modality= "MR"
            try:
                ds.StudyDate= patient["MRT_Datum_"+examination].strftime("%Y%m%d")
            except:
                ds.StudyDate= "20234000"
            ds.SeriesDescription= ["tfi65_psir_t1_SA_PSIR","LE_high-res_SAX_PSIR", "tfi65_psir_t1_11slices_SA_PSIR", 
                       "tfi65_psir_t1_12slices_SA_PSIR", "tfi65_psir_t1_SA11x_PSIR", "tfi65_psir_t1_SA_11x_PSIR",  
                       "tfi65_psir_t1_1slice_SA8x_PSIR", "tfi65_psir_t1_SA10x_PSIR", "tfi65_psir_t1_1slice_SA10x_PSIR", 
                       "tfi65_psir_t1_1slice_SA1_PSIR", "tfi65_psir_t1_1slice SA_PSIR","de_seg_high-res_sax_PSIR", 
                       "LE_high-res_avanto_sax_PSIR"]
            SeriesDescriptions=[]
            #Keys we have to get for c-get 
            #Unique key for PATIENT level
            ds.PatientID=None
            PatientIDs = []
            # Unique key for STUDY level
            ds.StudyInstanceUID= None
            StudyInstanceUIDs = []
            # Unique key for SERIES level
            ds.SeriesInstanceUID =None
            SeriesInstanceUIDs = []
            
            #get PatientID, StudyInstanceUID and SeriesInstanceUID
            assoc = ae.associate("pacsap-vip1",11112, ae_title="IMPAX6663RAD")
            if assoc.is_established:
                # Send the C-FIND request
                responses = assoc.send_c_find(ds, PatientRootQueryRetrieveInformationModelFind)
                for (status, identifier) in responses:
                    if status:
                        if status.Status!=0:
                            PatientIDs.append(identifier.PatientID)
                            StudyInstanceUIDs.append(identifier.StudyInstanceUID)
                            SeriesInstanceUIDs.append(identifier.SeriesInstanceUID)
                            SeriesDescriptions.append(identifier.SeriesDescription)
                    else:
                        print('Connection timed out, was aborted or received invalid response')
                # Release the association
                assoc.release()
            else:
                print('Association rejected, aborted or never connected')
            
            #download MR data
            if len(SeriesDescriptions)>0: 
                for k in range(len(SeriesInstanceUIDs)):
                    ds.PatientID= PatientIDs[k]
                    ds.StudyInstanceUID= StudyInstanceUIDs[k]
                    ds.SeriesInstanceUID= SeriesInstanceUIDs[k]
                    
                    #download PSIR of patient
                    handlers = [(evt.EVT_C_STORE, handle_store, [os.path.join(save_path, examination,'raw_dicoms', 'Patient_'+str(int(patient["Nummer"])))])]
                    assoc = ae.associate("pacsap-vip1",11112, ae_title="IMPAX6663RAD", ext_neg=[role], evt_handlers=handlers)
                    
                    if assoc.is_established:
                        # Use the C-GET service to send the identifier
                        responses = assoc.send_c_get(ds, PatientRootQueryRetrieveInformationModelGet)
                        for (status, identifier) in responses:
                            if status:
                                print('C-GET query status: 0x{0:04x}'.format(status.Status))
                            else:
                                print('Connection timed out, was aborted or received invalid response')
                    
                        # Release the association
                        assoc.release()
                        df.loc[i,"MR Sequenz_"+examination]=SeriesDescriptions[0]
                    else:
                        print('Association rejected, aborted or never connected')
            else:
                if ds.StudyDate == "20234000":
                    df.loc[i,"MR Sequenz_"+examination]="nicht vorhanden"
                else:
                    df.loc[i,"MR Sequenz_"+examination]="nicht gefunden"
    return df
        