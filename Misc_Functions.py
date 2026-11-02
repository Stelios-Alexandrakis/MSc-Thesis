'''.py που εμπεριέχει βοηθητικά Function για την λειουργία των κύριων script'''

#===ΒΙΒΛΙΟΘΗΚΕΣ===
#---Βασικές Βιβλιοθήκες---
import matplotlib.pyplot as plt
import spotpy as sp
import numpy as np
import os as os

def Dictionary_Merge(Default_Dictionary, Tested_Dictionary):
    '''Function που ελέγχει εαν το Tested_Dictionary περιέχει όλες τις απαιτούμενες τιμες που καθορίζονται απο τα αντικείμενα του default dictionary.
       Εάν τα περιέχει τότε οι τιμές του Tested_Dictionary παραμένουν, αλλιώς αντικαθιστόνται απο εκείνες του Default_Dictionary:
       INPUT: 1),2)Default_Dictionary, Tested_Dictionary = Λεξικά που περιέχουν κλειδιά με ίδια κωδικοποίηση (πχ σε παραμέτρους δεν χρησιμοποιείται μια το ελληνικό και μια το αγγλικό Κ) και τιμές για αυτές
                                                           , δεν απαιτείται να περιέχουν το ίδιο πλήθος αντικειμένων
       OUTPUT: 1)Λεξικό με κατάλληλο merge των δυο λεξικών'''
    
    Merged_Dictionary = {}
    Keys = list(Tested_Dictionary.keys())
    for k in Keys:
        if Tested_Dictionary[k] == -9999: #-9999 Placeholder for null dictionary value
            Merged_Dictionary[k] = Default_Dictionary[k]
        else:
            Merged_Dictionary[k] = Tested_Dictionary[k]

    return Merged_Dictionary
    

def ET_Ratio(PET_TS, ETA_TS):
    '''Function που παίρνει απο τα δεδομένα και τα αποτελέσματα του Ζυγού την εξατμισοδιαπνοή και κατασκευάζει χρονοσειρά του λόγου πραγματικής προς δυνητικής εξατμισοδιαπνοής
       INPUTS: 1) PET_TS =  NumPy Array που περιέχει την χρονοσειρά της δυνητικής εξατμισοδιαπνοής για την εξεταζόμενη περίοδο
               2) ETA_TS =  NumPy Array που περιέχει την χρονοσειρά της πραγματικής εξατμισοδιαπνοής για την εξεταζόμενη περίοδο
        OUTPUTS: 1) ET_Ratio = NumPy Array που περιέχει την χρονοσειρά του λόγου πραγματικής προς δυνητικής εξατμισοδιαπνοής'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import numpy as np

    #Κύριο Script
    _ratio = []
    for i,j in zip(PET_TS, ETA_TS):
        try:
            _x = j/i
            _ratio.append(_x)
        except ZeroDivisionError:
            raise ZeroDivisionError("ΔΕΝ ΗΤΑΝ ΔΥΝΑΤΟΣ Ο ΥΠΟΛΟΓΙΣΜΟΣ ΛΟΓΩ ΜΗΔΕΝΙΚΟΥ ΠΑΡΟΝΟΜΑΣΤΗ")
    
    ET_Ratio = np.array(_ratio)

    return ET_Ratio

def Make_Index(Time_Array, Alternating):
    '''Function που βρίσκει την θέση των ζητούμενων στοιχείων των χρονοσειρών βάσει του Alternating και φτιάχνει λίστα με flags για την θέση τους
     INPUTS:  1) Time_Array = Numpy Array των ημερομηνιών που χρησιμοποιήθηκαν
              2) Alternating = Μεταβλητή που καθορίζει τον τρόπο που διαχωρίζονται τα δεδομένα για Βαθμονόμηση/Επαλήθευση | 0 = Βαθμονόμηση σε ολόκληρη την χρονοσειρά, 1 = Βαθμονόμηση για μονά έτη, 2 = Βαθμονόμηση για ζυγά έτη, 3 = Βαθμονόμηση για μονά έτη & μόνο υγρούς μήνες(Σεπτέμβριο ως Μάιο), 4 = Βαθμονόμηση για ζυγά έτη & μόνο υγρούς μήνες
     OUTPUTS: 1) Flag_List = Λίστα με τιμές των index για ζητούμενες ημερομηνίες'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import numpy as np
    import pandas as pd

    #Κύριο Script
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




    

        
            

   
