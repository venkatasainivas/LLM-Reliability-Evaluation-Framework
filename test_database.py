
from modules.database import (
    create_evaluation_table,
    get_evaluation_history
)

create_evaluation_table()

history = get_evaluation_history()

print("\nEVALUATION HISTORY")
print(history)

print("\nTotal evaluations:", len(history))
