'''.py that contains additional help functions'''

#===LIBRARIES===
#---Basic---
import matplotlib.pyplot as plt
import spotpy as sp
import numpy as np
import os as os

def Dictionary_Merge(Default_Dictionary, Tested_Dictionary):
    '''Function that checks if the Tested_Dictionary contains all the required items from default dictionary.
       If they are already contained then the values Tested_Dictionary remain, else they are replaced by those of Default_Dictionary:
       INPUT: 1),2)Default_Dictionary, Tested_Dictionary = Dictionaries containing keys of the same formatiing (e.g. exact keys of parameter names) and their values. It is not required to be of the same length
       OUTPUT: 1)Merged = Appropriately merged dictionary'''
    
    Merged_Dictionary = {}
    Keys = list(Tested_Dictionary.keys())
    for k in Keys:
        if Tested_Dictionary[k] == -9999: #-9999 Placeholder for null dictionary value
            Merged_Dictionary[k] = Default_Dictionary[k]
        else:
            Merged_Dictionary[k] = Tested_Dictionary[k]

    return Merged_Dictionary
    

def ET_Ratio(PET_TS, ETA_TS):
    '''Function that used input data and Zygos results to calculate the timeseries of the ratio ET/PET.
       INPUTS: 1) PET_TS =  NumPy Array containing the TS values of PET for the examined period.
               2) ETA_TS =  NumPy Array containing the TS values of ET for the examined period.
        OUTPUTS: 1) ET_Ratio = NumPy Array containing the TS of the ET/PET ratio'''
    #===LIBRARIES===
    #---Main---
    import numpy as np

    #Main Script
    _ratio = []
    for i,j in zip(PET_TS, ETA_TS):
        try:
            _x = j/i
            _ratio.append(_x)
        except ZeroDivisionError:
            raise ZeroDivisionError("Calculation could not be excecuted. Denominator value cannot be zero")
    
    ET_Ratio = np.array(_ratio)

    return ET_Ratio

def Make_Index(Time_Array, Alternating):
    '''Function that locates and indexes the TS values required according to the Alternating variable using flag values
     INPUTS:  1) Time_Array = NumPy Array contating the dates of the TS
              2) Alternating = Variable that defined the way that data is splitted in Calibration and Validation periods for the Split Sample Test | 0 = Calibration with the entire TS, 1 = Calibration using only months from odd years, 2 = Calibration using only months from even years , 3 = Calibration using only wet months (September-May) from odd years, 4 = Calibration using only wet months (September-May) from even years
     OUTPUTS: 1) Flag_List = List with flag values for the required dates'''
    #===LIBRARIES===
    #---Main---
    import numpy as np
    import pandas as pd

    #Main Script
    Years = []
    Months = []
    for date in Time_Array[0]:
        _year = int(date[-2:].strip())
        _month = int(date[:2].replace("/","").strip())
        if Alternating == 3 or Alternating ==4:
            if _month >=9 or _month <=5:
                Months.append(1)
            else: Months.append(0)
        else: Months.append(1)

        if _year % 2 == 1:
            if Alternating == 1 or Alternating == 3:
                Years.append(1)
            else:
                Years.append(0)
        else:
            if Alternating == 1 or Alternating == 3:
                Years.append(0)
            else:
                Years.append(1)

    Test_Array = np.column_stack((Months,Years))
    Flag_List = []
    for month, year in zip(Months, Years):
        Flag_List.append(month*year)
    
    return Flag_List




    

        
            

   
