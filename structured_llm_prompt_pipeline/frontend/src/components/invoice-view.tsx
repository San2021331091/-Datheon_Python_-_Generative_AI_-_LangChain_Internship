"use client";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { InvoiceAnalysis } from "@/lib/types";
import { Building2, Calendar, CreditCard, Receipt, User } from "lucide-react";

function formatMoney(value: number | null, currency: string | null): string {
  if (value === null || value === undefined) return "—";
  const formatted = value.toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  return currency ? `${currency} ${formatted}` : formatted;
}

function statusVariant(
  status: string | null
): "default" | "secondary" | "destructive" | "outline" {
  switch (status) {
    case "paid":
      return "default";
    case "overdue":
    case "cancelled":
      return "destructive";
    case "pending":
    case "partially_paid":
    case "unpaid":
      return "secondary";
    default:
      return "outline";
  }
}

export function InvoiceView({ data }: { data: InvoiceAnalysis }) {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="min-w-0">
          <CardHeader className="pb-1.5">
            <CardTitle className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              <Receipt className="size-3.5 shrink-0" />
              Invoice Number
            </CardTitle>
          </CardHeader>
          <CardContent>
            <p className="break-words font-mono text-base font-semibold">
              {data.invoice_number ?? <span className="text-muted-foreground">null</span>}
            </p>
          </CardContent>
        </Card>

        <Card className="min-w-0">
          <CardHeader className="pb-1.5">
            <CardTitle className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              <CreditCard className="size-3.5 shrink-0" />
              Total Amount
            </CardTitle>
          </CardHeader>
          <CardContent>
            <p className="break-words text-base font-semibold">
              {formatMoney(data.total_amount, data.currency)}
            </p>
          </CardContent>
        </Card>

        <Card className="min-w-0">
          <CardHeader className="pb-1.5">
            <CardTitle className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              <Calendar className="size-3.5 shrink-0" />
              Dates
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-0.5 text-xs">
            <div className="flex justify-between gap-2">
              <span className="text-muted-foreground">Issued:</span>
              <span className="font-mono">{data.invoice_date ?? "null"}</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-muted-foreground">Due:</span>
              <span className="font-mono">{data.due_date ?? "null"}</span>
            </div>
          </CardContent>
        </Card>

        <Card className="min-w-0">
          <CardHeader className="pb-1.5">
            <CardTitle className="text-xs font-medium text-muted-foreground">
              Payment Status
            </CardTitle>
          </CardHeader>
          <CardContent>
            <Badge variant={statusVariant(data.payment_status)} className="capitalize">
              {data.payment_status ? data.payment_status.replaceAll("_", " ") : "Not specified"}
            </Badge>
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <Card className="min-w-0">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-sm font-medium">
              <Building2 className="size-4 shrink-0 text-muted-foreground" />
              Seller / Vendor
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-1 text-sm">
            <p className="break-words font-medium">
              {data.seller.name ?? <span className="text-muted-foreground">null</span>}
            </p>
            <p className="break-words text-xs text-muted-foreground">
              {data.seller.address ?? "Address not provided"}
            </p>
          </CardContent>
        </Card>

        <Card className="min-w-0">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-sm font-medium">
              <User className="size-4 shrink-0 text-muted-foreground" />
              Customer / Bill To
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-1 text-sm">
            <p className="break-words font-medium">
              {data.customer.name ?? <span className="text-muted-foreground">null</span>}
            </p>
            <p className="break-words text-xs text-muted-foreground">
              {data.customer.billing_address ?? "Billing address not provided"}
            </p>
          </CardContent>
        </Card>
      </div>

      <Card className="min-w-0">
        <CardHeader className="pb-2">
          <CardTitle className="text-sm font-medium">
            Line Items ({data.items.length})
          </CardTitle>
        </CardHeader>
        <CardContent>
          {data.items.length === 0 ? (
            <p className="text-sm text-muted-foreground">No line items extracted.</p>
          ) : (
            <>
              {/* Mobile card layout for line items */}
              <div className="space-y-2.5 sm:hidden">
                {data.items.map((item, idx) => (
                  <div
                    key={`${item.description}-${idx}`}
                    className="space-y-1.5 rounded-lg border p-3 text-xs"
                  >
                    <p className="font-medium leading-snug">{item.description}</p>
                    <div className="grid grid-cols-3 gap-2 pt-1 text-[11px] text-muted-foreground">
                      <div>
                        <span className="block">Qty</span>
                        <span className="font-mono font-medium text-foreground">
                          {item.quantity}
                        </span>
                      </div>
                      <div>
                        <span className="block">Unit Price</span>
                        <span className="font-mono font-medium text-foreground">
                          {formatMoney(item.unit_price, data.currency)}
                        </span>
                      </div>
                      <div className="text-right">
                        <span className="block">Total</span>
                        <span className="font-mono font-semibold text-foreground">
                          {formatMoney(item.total, data.currency)}
                        </span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              {/* Tablet / desktop table layout */}
              <div className="hidden sm:block">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Description</TableHead>
                      <TableHead className="text-right">Qty</TableHead>
                      <TableHead className="text-right">Unit Price</TableHead>
                      <TableHead className="text-right">Line Total</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {data.items.map((item, idx) => (
                      <TableRow key={`${item.description}-${idx}`}>
                        <TableCell className="font-medium whitespace-normal">
                          {item.description}
                        </TableCell>
                        <TableCell className="text-right font-mono">{item.quantity}</TableCell>
                        <TableCell className="text-right font-mono">
                          {formatMoney(item.unit_price, data.currency)}
                        </TableCell>
                        <TableCell className="text-right font-mono font-medium">
                          {formatMoney(item.total, data.currency)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            </>
          )}

          <Separator className="my-4" />

          <div className="w-full space-y-1.5 text-sm sm:ml-auto sm:max-w-xs">
            <div className="flex justify-between gap-2">
              <span className="text-muted-foreground">Subtotal</span>
              <span className="font-mono">{formatMoney(data.subtotal, data.currency)}</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-muted-foreground">Discount</span>
              <span className="font-mono">{formatMoney(data.discount, data.currency)}</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-muted-foreground">Tax</span>
              <span className="font-mono">{formatMoney(data.tax, data.currency)}</span>
            </div>
            <Separator />
            <div className="flex justify-between gap-2 font-semibold">
              <span>Total Amount</span>
              <span className="font-mono">{formatMoney(data.total_amount, data.currency)}</span>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
