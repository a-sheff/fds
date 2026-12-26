import glob
import os
import re

print("Series,Case,Wall Clock Time (h),Processes,CPU hours,Git Hash,Date")
files = sorted(glob.glob('*/Current_Results/*.out'))
for filepath in files:
    nprocs = 1
    githash = ""
    revdate = ""
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            m_np = re.search(r"Number of MPI Processes:\s*(\d+)", line)
            if m_np:
                nprocs = int(m_np.group(1))
            m_rev = re.search(r"Revision\s*:\s*(.+)", line)
            if m_rev:
                githash = m_rev.group(1).strip()
            m_date = re.search(r"Revision Date\s*:\s*(.+)", line)
            if m_date:
                revdate = m_date.group(1).strip()
            m_time = re.search(r"Total Elapsed.*?:\s*([0-9eE.+-]+)", line)
            if m_time:
                elapsed_h = float(m_time.group(1)) / 3600.0
                parts = filepath.split(os.sep)
                series = parts[0] if len(parts) >= 3 else ""
                case = os.path.splitext(os.path.basename(filepath))[0]
                print(f"{series},{case},{elapsed_h},{nprocs},{nprocs * elapsed_h},{githash},{revdate}")
