-- Marks the gaps that wait for data or a decision ([text]{.gap}) in red in the PDF, so they are easy
-- to find. Remove nothing else.
function Span(el)
  if el.classes:includes("gap") then
    if FORMAT:match("latex") then
      table.insert(el.content, 1, pandoc.RawInline("latex", "\\textcolor{red}{"))
      table.insert(el.content, pandoc.RawInline("latex", "}"))
      return el.content
    end
  end
end
